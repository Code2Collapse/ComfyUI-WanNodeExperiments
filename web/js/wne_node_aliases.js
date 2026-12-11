// WNE node name aliases (L9.517).
// This pack registers its vendored Kijai WanVideoWrapper nodes as "WNE_<name>" and its Animate-Plus port as
// "WNE_AP_<name>", but skips both copies when the upstream pack is installed. A workflow saved with one naming then
// opens with missing nodes under the other. Before a graph is configured, every node type that is not registered is
// renamed to the registered spelling, when exactly that exists. Registered types are never touched.
import { app } from "/scripts/app.js";

const PREFIXES = ["WNE_AP_", "WNE_"];

export function wneAliasFor(type, registered) {
    if (typeof type !== "string" || !type || type in registered) return null;
    for (const p of PREFIXES) {
        if (type.startsWith(p)) {
            const plain = type.slice(p.length);
            return plain in registered ? plain : null;
        }
    }
    for (const p of PREFIXES) {
        if (p + type in registered) return p + type;
    }
    return null;
}

export function wneRenameGraph(graph, registered) {
    let n = 0;
    const visit = (nodes) => {
        if (!Array.isArray(nodes)) return;
        for (const node of nodes) {
            const to = node && wneAliasFor(node.type, registered);
            if (to) {
                node.type = to;
                n++;
            }
        }
    };
    visit(graph?.nodes);
    for (const sg of graph?.definitions?.subgraphs || []) visit(sg?.nodes);
    return n;
}

app.registerExtension({
    name: "WNE.NodeAliases",
    beforeConfigureGraph(graph) {
        try {
            const registered = globalThis.LiteGraph?.registered_node_types || {};
            const n = wneRenameGraph(graph, registered);
            if (n) console.info(`[WNE] ${n} node(s) opened under the installed node names`);
        } catch (e) {
            console.warn("[WNE] node name aliases skipped:", e);
        }
    },
});
