"""
media_proxy.py — server-side edit-proxy generation (Resolve/Premiere pattern).

WHY THIS EXISTS (system design)
-------------------------------
The browser can only PLAY web codecs (H.264/VP9/AV1). media_probe.py already
gives the timeline thumbnails + metadata for ProRes/EXR/MXF/DNxHD sources,
but real-time PLAYBACK of those sources in the WanDirector player and the
Video Comparer needs an actual playable stream. The industry answer is the
proxy workflow: transcode once, in the background, to a small frame-accurate
H.264 mp4; every UI player uses the proxy; the RENDER path keeps reading the
untouched original. Source media is never modified.

Endpoint
--------
GET /wne/media_proxy?file=<input-relative>&height=720
→ { ok, status: "ready"|"building"|"error", url?, progress?, error?, key }

- `file` resolves strictly inside ComfyUI/input (same guard as media_probe).
- Proxies land in ComfyUI temp under `wne_proxies/` and are served through
  ComfyUI's own /view endpoint (type=temp), so no new static route is needed.
- Cache key = sha1(source realpath + mtime + size + height): editing or
  replacing the source automatically invalidates its proxy.
- Frame-accuracy: fps is NOT changed; only spatial scale (and codec) change,
  so frame N of the proxy == frame N of the original.
- L9.404: a source whose pixel format has alpha (ProRes 4444 yuva444p10le, PNG / QuickTime RLE rgba, ...) gets a
  VP9 yuva420p WebM proxy instead (`<key>.webm`, url ends `&alpha=1&filename=<key>.webm`, response adds
  has_alpha / alpha: true) so the players can show it over a checkerboard. Written with PyAV (the same encoder,
  pixel format, settings and availability check as CNP's Load Video alpha proxy); video only, no audio track.
  Without a VP9 yuva420p encoder the opaque H.264 proxy is built as before and the response carries a `warning`.
  Sources without alpha are untouched: same file, same response fields.
- Disk ceiling: setting C2C > WNE > Video > proxy cache (c2c.wne.proxyCacheMB, default 2048 MB);
  the WNE_PROXY_CACHE_MB env var wins when set. Oldest proxies
  are evicted before a new job when over the ceiling.

Author: Code2Collapse. Apache-2.0.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import threading

log = logging.getLogger("WanNodeExperiments")

_SUBDIR = "wne_proxies"
_CACHE_MB = 2048.0  # default; the live value comes from _cache_mb()


def _cache_mb() -> float:
    """Disk ceiling in MB: WNE_PROXY_CACHE_MB when set, else the C2C setting c2c.wne.proxyCacheMB (L3.02)."""
    try:
        from ..._c2c_saved_setting import get as _c2c_setting
    except ImportError:  # loaded outside the pack package (tests import the module directly)
        try:
            from _c2c_saved_setting import get as _c2c_setting  # type: ignore
        except ImportError:
            return float(os.environ.get("WNE_PROXY_CACHE_MB", _CACHE_MB) or _CACHE_MB)
    return float(_c2c_setting("c2c.wne.proxyCacheMB", _CACHE_MB, env="WNE_PROXY_CACHE_MB", parse=float))

# Extensions the browser can (almost always) play natively — no proxy needed
# unless the container hides a non-web codec; the client may still request one
# if native playback errors out.
WEB_SAFE_EXTS = (".mp4", ".webm", ".m4v", ".ogv")

_jobs: dict = {}
_jobs_lock = threading.Lock()
_alpha_probe: dict = {}          # key -> bool: does the source carry alpha (probed once per proxy key)


def _input_dir() -> str:
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:  # noqa: BLE001
        return os.getcwd()


def _proxy_dir() -> str:
    try:
        import folder_paths
        base = folder_paths.get_temp_directory()
    except Exception:  # noqa: BLE001
        base = os.path.join(os.getcwd(), "temp")
    d = os.path.join(base, _SUBDIR)
    os.makedirs(d, exist_ok=True)
    return d


def _resolve_safe(name: str) -> str | None:
    base = os.path.realpath(_input_dir())
    p = os.path.realpath(os.path.join(base, str(name).strip().lstrip("/\\")))
    if p == base or p.startswith(base + os.sep):
        return p
    return None


def _key_for(path: str, height: int) -> str:
    st = os.stat(path)
    raw = f"{os.path.realpath(path)}|{st.st_mtime_ns}|{st.st_size}|{height}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _evict_over_ceiling(incoming_hint_mb: float = 0.0) -> None:
    """Keep the proxy dir under WNE_PROXY_CACHE_MB by deleting oldest files."""
    d = _proxy_dir()
    files = []
    total = 0.0
    for n in os.listdir(d):
        p = os.path.join(d, n)
        try:
            st = os.stat(p)
        except OSError:
            continue
        files.append((st.st_mtime, st.st_size, p))
        total += st.st_size / 1e6
    budget = max(64.0, _cache_mb()) - incoming_hint_mb
    if total <= budget:
        return
    for _, size, p in sorted(files):
        try:
            os.remove(p)
            total -= size / 1e6
            log.info("[WanNodeExperiments] proxy cache evicted %s", os.path.basename(p))
        except OSError:
            pass
        if total <= budget:
            break


def _duration_sec(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        return float((json.loads(out.stdout or "{}").get("format") or {}).get("duration") or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


_RGB_PIX = ("rgb", "bgr", "argb", "abgr", "gbr", "pal8", "rgba", "bgra", "0rgb", "0bgr", "x2rgb", "x2bgr")


def _is_rgb_source(path: str) -> bool:
    """The source's pixels are RGB (a PNG / ProRes 4444 RGB / GIF clip), so making the proxy converts RGB -> YUV."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30)
        pix = str(((json.loads(out.stdout or "{}").get("streams") or [{}])[0]).get("pix_fmt") or "")
        return pix.startswith(_RGB_PIX)
    except Exception:  # noqa: BLE001
        return False


def _build_proxy(src: str, dst: str, height: int, key: str) -> None:
    """ffmpeg transcode in a worker thread; progress goes into _jobs[key]."""
    dur = _duration_sec(src)
    tmp = dst + ".part.mp4"
    # -vf scale only DOWN (never upscale); -2 keeps aspect + even dims. fps is
    # left untouched so the proxy stays frame-accurate to the original.
    vf = f"scale=-2:'min({int(height)},ih)':flags=bicubic,format=yuv420p"
    tags = []
    if _is_rgb_source(src):
        # L9.67: an RGB source converts with ffmpeg's default BT.601 matrix into an untagged file, which players show
        # as BT.709 (pure green 40/255 off, measured). Convert with BT.709 limited and say so. A YUV source keeps its
        # own matrix and tags (ffmpeg carries them over); forcing BT.709 there would shift an untagged HD clip.
        vf = (f"scale=-2:'min({int(height)},ih)':flags=bicubic:out_color_matrix=bt709:out_range=tv,"
              "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
        tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", src, "-vf", vf, *tags,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart",
           "-progress", "pipe:1", tmp]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1)
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.strip()
            if line.startswith("out_time_ms=") and dur > 0:
                try:
                    done = int(line.split("=", 1)[1]) / 1e6
                    with _jobs_lock:
                        _jobs[key]["progress"] = max(0.0, min(0.99, done / dur))
                except ValueError:
                    pass
        proc.wait(timeout=3600)
        if proc.returncode != 0:
            err = (proc.stderr.read() if proc.stderr else "")[-400:]
            raise RuntimeError(f"ffmpeg exited {proc.returncode}: {err}")
        os.replace(tmp, dst)
        with _jobs_lock:
            _jobs[key].update(status="ready", progress=1.0)
        log.info("[WanNodeExperiments] proxy ready: %s (%.1f MB)",
                 os.path.basename(dst), os.path.getsize(dst) / 1e6)
    except Exception as exc:  # noqa: BLE001
        try:
            os.remove(tmp)
        except OSError:
            pass
        with _jobs_lock:
            _jobs[key].update(status="error", error=str(exc)[:300])
        log.warning("[WanNodeExperiments] proxy build failed for %s: %s", src, exc)


def _view_url(fname: str) -> str:
    return f"/view?filename={fname}&subfolder={_SUBDIR}&type=temp"


# ── L9.404: alpha sources -> VP9 yuva420p WebM proxy ──────────────────────────────────────────────────────────────
# PORTED FROM: Code2Collapse/ComfyUI-CustomNodePacks nodes/c2c_video/routes.py (_alpha_encoder_available,
# _encode_alpha_preview) and c2c_core/video/testmedia.py (_rgb_to_yuv, _tag_bt709), Apache-2.0, same author.
# WNE cannot import CNP, so the minimal encode logic lives here. libvpx writes the alpha as BlockAdditional +
# alpha_mode=1, which Chrome / Firefox play with transparency (FFmpeg's native vp9 DECODER drops it: decode with
# libvpx-vp9 to check).
_ALPHA_CODEC = "libvpx-vp9"
_ALPHA_PIX = "yuva420p"
_ALPHA_GOP = 12
_BT709 = 1                                   # PyAV 17 colour tags are AVColor* integer enums
_RANGE_TV = 1
_SWS_FLAGS = 0x4 | 0x40000 | 0x2000 | 0x4000  # BICUBIC | ACCURATE_RND | FULL_CHR_H_INT | FULL_CHR_H_INP
_ALPHA_PIX_RE = re.compile(r"^(yuva|rgba|bgra|argb|abgr|gbrap|ya8|ya16)")
ALPHA_FALLBACK_NOTE = ("This clip has alpha, but this PyAV/FFmpeg build has no VP9 encoder for yuva420p "
                       "(libvpx-vp9): the preview proxy is opaque H.264. The source file keeps its alpha.")


def _alpha_encoder_available() -> bool:
    """True when PyAV can write VP9 yuva420p (the same check as CNP routes._alpha_encoder_available)."""
    try:
        import av

        c = av.Codec(_ALPHA_CODEC, "w")
        return any(getattr(f, "name", "") == _ALPHA_PIX for f in (c.video_formats or ()))
    except Exception:  # noqa: BLE001
        return False


def _source_pix_fmt(path: str) -> str:
    try:
        import av

        with av.open(path) as c:
            st = c.streams.video[0]
            return str(st.codec_context.pix_fmt or "")
    except Exception:  # noqa: BLE001 - not a video PyAV can read: no alpha proxy, the ffmpeg path decides
        return ""


def _source_has_alpha(path: str) -> bool:
    return bool(_ALPHA_PIX_RE.match(_source_pix_fmt(path)))


def _alpha_view_url(fname: str) -> str:
    """alpha=1 and the .webm name at the END: both front-end checks (/\\.webm(\\?|$)/ and /alpha=1/) see it."""
    return f"/view?subfolder={_SUBDIR}&type=temp&alpha=1&filename={fname}"


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def _encode_alpha_proxy(src: str, dst: str, height: int, key: str | None = None) -> int:
    """Decode ``src`` with PyAV and write a VP9 yuva420p WebM at ``dst`` (scaled DOWN to ``height``, every frame, the
    source frame rate). An RGB(A) source converts with BT.709 limited and says so in the file (as the H.264 path,
    L9.67); a YUV(A) source keeps its own matrix and tags. Returns the frame count; raises on failure."""
    from fractions import Fraction

    import av

    with av.open(src) as ic:
        ist = ic.streams.video[0]
        icc = ist.codec_context
        iw, ih = int(icc.width), int(icc.height)
        oh = _even(min(int(height), ih))
        ow = _even(iw * oh / float(ih))
        rate = ist.average_rate or ist.guessed_rate or Fraction(24)
        total = int(ist.frames or 0) or int(float(ist.duration * ist.time_base) * float(rate)
                                             if ist.duration and ist.time_base else 0)
        rgb_src = str(icc.pix_fmt or "").startswith(_RGB_PIX)
        with av.open(dst, mode="w", format="webm") as oc:
            ost = oc.add_stream(_ALPHA_CODEC, rate=Fraction(rate).limit_denominator(1_000_000))
            ost.width, ost.height, ost.pix_fmt = ow, oh, _ALPHA_PIX
            occ = ost.codec_context
            if rgb_src:
                occ.color_primaries = occ.color_trc = occ.colorspace = _BT709
                occ.color_range = _RANGE_TV
            else:                                   # carry the source's own tags over (as ffmpeg does)
                for attr in ("color_primaries", "color_trc", "colorspace", "color_range"):
                    try:
                        setattr(occ, attr, getattr(icc, attr))
                    except Exception:  # noqa: BLE001
                        pass
            occ.gop_size = _ALPHA_GOP
            ost.options = {"crf": "32", "b": "0", "deadline": "realtime", "cpu-used": "8",
                           "g": str(_ALPHA_GOP), "auto-alt-ref": "0"}
            k = 0
            for frame in ic.decode(ist):
                if rgb_src:
                    vf = frame.reformat(width=ow, height=oh, format=_ALPHA_PIX, dst_colorspace=_BT709,
                                        dst_color_range=_RANGE_TV, interpolation=_SWS_FLAGS)
                else:                               # YUV(A) -> YUVA: scale + subsample, the matrix is untouched
                    vf = frame.reformat(width=ow, height=oh, format=_ALPHA_PIX, interpolation=_SWS_FLAGS)
                vf.pts = k
                k += 1
                for packet in ost.encode(vf):
                    oc.mux(packet)
                if key is not None and total > 0 and k % 8 == 0:
                    with _jobs_lock:
                        if key in _jobs:
                            _jobs[key]["progress"] = max(0.0, min(0.99, k / total))
            for packet in ost.encode(None):
                oc.mux(packet)
    if k == 0:
        raise RuntimeError("no video frames decoded")
    return k


def _build_alpha_proxy(src: str, dst: str, mp4_dst: str, height: int, key: str) -> None:
    """Worker thread: the alpha proxy; when it fails, the opaque H.264 proxy (``mp4_dst``) with a warning."""
    tmp = dst + ".part.webm"
    try:
        n = _encode_alpha_proxy(src, tmp, height, key)
        os.replace(tmp, dst)
        with _jobs_lock:
            _jobs[key].update(status="ready", progress=1.0)
        log.info("[WanNodeExperiments] alpha proxy ready: %s (%d frames, %.1f MB)",
                 os.path.basename(dst), n, os.path.getsize(dst) / 1e6)
    except Exception as exc:  # noqa: BLE001
        try:
            os.remove(tmp)
        except OSError:
            pass
        note = f"alpha proxy failed ({type(exc).__name__}: {exc})"[:240] + " - the preview proxy is opaque H.264."
        log.warning("[WanNodeExperiments] %s: %s", src, note)
        with _jobs_lock:
            _jobs[key].update(alpha=False, warning=note, progress=0.0)
        _build_proxy(src, mp4_dst, height, key)


def request_proxy(name: str, height: int = 720) -> dict:
    """Core logic (sync, cheap): return status for the given source file."""
    path = _resolve_safe(name)
    if not path or not os.path.isfile(path):
        return {"ok": False, "status": "error", "error": f"not found: {name}"}
    height = max(144, min(1080, int(height)))
    key = _key_for(path, height)
    fname = f"{key}.mp4"
    dst = os.path.join(_proxy_dir(), fname)
    afname = f"{key}.webm"                           # L9.404: the alpha proxy of an alpha source
    adst = os.path.join(_proxy_dir(), afname)
    with _jobs_lock:
        warning = (_jobs.get(key) or {}).get("warning")
    if _stale_opaque(key, path, dst, adst, warning):
        out = None                                   # a pre-L9.404 opaque .mp4 of an alpha source: rebuild as alpha
    else:
        out = _ready(key, fname, dst, afname, adst, warning)
    if out is not None:
        return out
    with _jobs_lock:
        job = _jobs.get(key)
        if job and job.get("status") == "building":
            return _building(key, job)
    alpha_src = _source_has_alpha(path)
    use_alpha = alpha_src and _alpha_encoder_available()
    with _jobs_lock:
        job = _jobs.get(key)
        if job and job.get("status") == "building":
            return _building(key, job)
        if job and job.get("status") == "ready" and not (use_alpha and not os.path.isfile(adst)):
            # the build finished between the file check above and here: answer ready, never build it twice
            out = _ready(key, fname, dst, afname, adst, job.get("warning"))
            if out is not None:
                return out
        if job and job.get("status") == "error":
            # allow retry: fall through and restart
            pass
        _jobs[key] = {"status": "building", "progress": 0.0}
        if use_alpha:
            _jobs[key]["alpha"] = True
        elif alpha_src:
            _jobs[key]["warning"] = ALPHA_FALLBACK_NOTE
            log.warning("[WanNodeExperiments] %s: %s", name, ALPHA_FALLBACK_NOTE)
        resp = _building(key, _jobs[key])
    _evict_over_ceiling(incoming_hint_mb=200.0)
    if use_alpha:
        threading.Thread(target=_build_alpha_proxy, args=(path, adst, dst, height, key),
                         daemon=True, name=f"wne-proxy-{key[:8]}").start()
    else:
        threading.Thread(target=_build_proxy, args=(path, dst, height, key),
                         daemon=True, name=f"wne-proxy-{key[:8]}").start()
    return resp


def _stale_opaque(key: str, path: str, dst: str, adst: str, warning: str | None) -> bool:
    """True when only an opaque H.264 proxy exists for a source WITH alpha and no fallback reason is known: an .mp4
    cached before L9.404 (same key). The alpha probe runs once per key (cached), so an RGB source pays one PyAV open."""
    if warning or os.path.isfile(adst) or not os.path.isfile(dst):
        return False
    has = _alpha_probe.get(key)
    if has is None:
        has = _source_has_alpha(path)
        _alpha_probe[key] = has
    return bool(has) and _alpha_encoder_available()


def _ready(key: str, fname: str, dst: str, afname: str, adst: str, warning: str | None) -> dict | None:
    """The "ready" answer when a proxy file exists. The alpha .webm first (an RGB source never has one, so it answers
    exactly as before); a stale opaque .mp4 must not hide a newer alpha proxy."""
    if os.path.isfile(adst):
        return {"ok": True, "status": "ready", "url": _alpha_view_url(afname),
                "key": key, "progress": 1.0, "has_alpha": True, "alpha": True}
    if os.path.isfile(dst):
        out = {"ok": True, "status": "ready", "url": _view_url(fname),
               "key": key, "progress": 1.0}
        if warning:                                  # L9.404: an alpha source shown opaque says so
            out["warning"] = warning
        return out
    return None


def _building(key: str, job: dict) -> dict:
    """The "building" answer; L9.404 adds has_alpha / warning only for alpha sources (RGB: the same fields)."""
    out = {"ok": True, "status": "building", "key": key, "progress": job.get("progress", 0.0)}
    if job.get("alpha"):
        out["has_alpha"] = True
    if job.get("warning"):
        out["warning"] = job["warning"]
    return out


def _register_route() -> None:
    try:
        from server import PromptServer  # type: ignore
        from aiohttp import web
    except Exception as exc:  # noqa: BLE001
        log.warning("[WanNodeExperiments] media_proxy route not registered (no server): %s", exc)
        return

    routes = PromptServer.instance.routes

    @routes.get("/wne/media_proxy")
    async def media_proxy(request):  # noqa: ANN001
        q = request.rel_url.query
        name = q.get("file", "")
        try:
            height = int(q.get("height", "720"))
        except ValueError:
            height = 720
        try:
            result = request_proxy(name, height)
            status = 200 if result.get("ok") else 404
            return web.json_response(result, status=status)
        except Exception as exc:  # noqa: BLE001
            log.warning("[WanNodeExperiments] media_proxy failed for %s: %s", name, exc)
            return web.json_response({"ok": False, "status": "error",
                                      "error": str(exc)}, status=500)

    log.info("[WanNodeExperiments] media_proxy endpoint registered: GET /wne/media_proxy")


_register_route()
