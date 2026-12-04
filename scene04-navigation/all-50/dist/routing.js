"use strict";

globalThis.createParkingRouter = function createParkingRouter(layout) {
    const { nodes, edges } = layout;
    const roads = new Map();
    const accesses = new Map();
    const parkingEntries = new Map();
    const slots = new Map(layout.slots.map((slot) => [slot.id, slot]));
    const cache = new Map();
    const pixelDistance = (first, second) => Math.hypot(
        nodes[first][0] - nodes[second][0], nodes[first][1] - nodes[second][1],
    );
    let weightPerPixel = Infinity;

    for (const edge of edges) {
        if (!Object.hasOwn(nodes, edge.from) || !Object.hasOwn(nodes, edge.to)
                || !Number.isFinite(edge.distance) || edge.distance <= 0) {
            throw new Error(`Invalid lane edge: ${edge.from} → ${edge.to}`);
        }
        const separation = pixelDistance(edge.from, edge.to);
        if (separation > 0) weightPerPixel = Math.min(weightPerPixel, edge.distance / separation);
        if (edge.kind === "road" || edge.kind === "entrance") {
            if (!roads.has(edge.from)) roads.set(edge.from, []);
            roads.get(edge.from).push(edge);
        } else if (edge.kind === "parking_access") {
            if (!accesses.has(edge.to)) accesses.set(edge.to, []);
            accesses.get(edge.to).push(edge);
        } else if (edge.kind === "parking_entry") {
            parkingEntries.set(`${edge.from}/${edge.to}`, edge);
        }
    }

    // This scale makes straight-line distance a lower bound even when scene
    // coordinates and edge lengths use different units or rounding.
    const lowerBoundScale = Number.isFinite(weightPerPixel) ? weightPerPixel : 0;

    function search(slot) {
        const start = "ENTRY";
        const goal = slot.target;
        const finalEdge = parkingEntries.get(`${slot.access}/${goal}`);
        if (!finalEdge) return null;
        const approaches = new Map((accesses.get(slot.access) ?? []).map((edge) => [edge.from, edge]));
        const distance = new Map([[start, 0]]);
        const previous = new Map();
        const open = new Set([start]);
        const priority = new Map([[start, lowerBoundScale * pixelDistance(start, goal)]]);

        while (open.size) {
            let current;
            for (const id of open) {
                if (current === undefined || priority.get(id) < priority.get(current)) current = id;
            }
            if (current === goal) {
                const nodeIds = [];
                for (let id = current; id !== undefined; id = previous.get(id)) nodeIds.push(id);
                nodeIds.reverse();
                return { distance: distance.get(goal), nodeIds, points: nodeIds.map((id) => nodes[id]) };
            }
            open.delete(current);

            const neighbors = [...(roads.get(current) ?? [])];
            if (approaches.has(current)) neighbors.push(approaches.get(current));
            if (current === slot.access) neighbors.push(finalEdge);
            for (const edge of neighbors) {
                const candidate = distance.get(current) + edge.distance;
                if (candidate >= (distance.get(edge.to) ?? Infinity)) continue;
                distance.set(edge.to, candidate);
                priority.set(edge.to, candidate + lowerBoundScale * pixelDistance(edge.to, goal));
                previous.set(edge.to, current);
                open.add(edge.to);
            }
        }
        return null;
    }

    return (slotId) => {
        const slot = slots.get(slotId);
        if (!slot) return null;
        if (!cache.has(slotId)) cache.set(slotId, search(slot));
        return cache.get(slotId);
    };
};
