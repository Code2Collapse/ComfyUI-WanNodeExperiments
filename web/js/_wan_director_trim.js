// _wan_director_trim.js — pure trim/resize helpers for the WanDirector timeline.
// No imports, no DOM: unit-tested from pytest through a node subprocess.

// Source length in timeline frames for a clip that is backed by media
// (audio file or video file — SCENE or CONTROL track), else 0 (unbounded).
export function wdSourceFrames(seg) {
    if (!seg) return 0;
    if (seg.audioDurationFrames > 0) return seg.audioDurationFrames;
    if (seg.type === "video" && seg.srcDurationFrames > 0) return seg.srcDurationFrames;
    return 0;
}

// True when the clip carries a source offset (trimStart) that must track
// its left edge: audio clips, CONTROL-track videos and SCENE-track videos.
export function wdHasSourceTrim(segType, seg) {
    return segType === "audio" || segType === "video" || seg?.type === "video";
}

// Left-edge resize. `wantStart` is the (already snapped) requested start.
// Returns {start, length, trimStart} or null when the result would be shorter
// than minLen. Guarantees: start >= 0, trimStart >= 0 (never before source
// frame 0), end edge fixed; trimStart + length is preserved (never grows).
export function wdClampLeftResize({ origStart, origLength, origTrim, wantStart, minLen, hasTrim, srcFrames }) {
    const end = origStart + origLength;
    let start = Math.max(0, Math.round(wantStart));
    const trim0 = origTrim || 0;
    if (hasTrim) {
        // Earliest start: the edge that exposes source frame 0.
        start = Math.max(start, origStart - trim0);
        // With the end edge fixed, trimStart + length is invariant, so a clip
        // that fit its source (trimStart + length <= srcFrames) still fits;
        // overruns are capped by the right-edge clamp (wdClampRightLength).
    }
    const length = end - start;
    if (length < minLen) return null;
    const trimStart = hasTrim ? Math.max(0, trim0 + (start - origStart)) : undefined;
    return { start, length, trimStart };
}

// Right-edge resize cap: length <= source frames remaining after trimStart.
export function wdClampRightLength(length, seg, minLen) {
    const src = wdSourceFrames(seg);
    if (src > 0) length = Math.min(length, src - (seg.trimStart || 0));
    return Math.max(minLen, length);
}
