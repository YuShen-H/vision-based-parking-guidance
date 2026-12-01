"use strict";

globalThis.buildParkingLayout = function buildParkingLayout(site) {
    const nodes = { ENTRY: [209, 756] };
    const edges = [];
    const slots = [];
    const add = (from, to, kind) => {
        const [x, y] = nodes[from];
        const [endX, endY] = nodes[to];
        edges.push({ from, to, kind, distance: Math.hypot(endX - x, endY - y) });
    };

    // Arrow directions in the BEV: west side northbound, upper lane
    // eastbound and lower lane westbound. The east connector is schematic.
    const lanes = [
        { axis: 1, points: [[191, 714], [168, 658], [159, 533], [157, 399],
            [162, 324], [183, 286], [221, 271], [246, 275]] },
        { axis: 0, points: [[270, 280], [1510, 280]] },
        { axis: 1, points: [[1549, 297], [1570, 344], [1563, 420], [1568, 530],
            [1580, 657], [1592, 746], [1606, 831], [1607, 858], [1595, 875]] },
        { axis: 0, points: [[1558, 872], [1424, 873], [1399, 850], [1369, 797]] },
        { axis: 0, points: [[1360, 797], [325, 797]] },
    ].map((lane) => ({ ...lane, accesses: [] }));

    const configuration = {
        N: { lane: 1, mouth: [2, 3], turn: 7 },
        M: { lane: 1, mouth: [0, 1], turn: -9 },
        C: { lane: 4, mouth: [2, 3], turn: 10 },
        S: { lane: 4, mouth: [0, 1], turn: 8 },
        E: { lane: 2, mouth: [0, 3], turn: -9 },
    };

    for (const slot of site.slots) {
        const { lane, mouth, turn } = configuration[slot.id[0]];
        const road = lanes[lane];
        const [a, b] = mouth.map((i) => slot.quad[i]);
        const center = [0, 1].map((axis) => slot.quad.reduce((sum, p) => sum + p[axis], 0) / 4);
        const boundary = a.map((coordinate, axis) => (coordinate + b[axis]) / 2);
        const delta = boundary.map((coordinate, axis) => coordinate - center[axis]);
        const length = Math.hypot(...delta);
        const access = boundary.map((coordinate, axis) => coordinate + 10 * delta[axis] / length);
        const laneAxis = 1 - road.axis;
        const laneCoordinate = road.points[0][laneAxis];
        const along = access[road.axis] + turn;
        const position = Math.abs(delta[laneAxis]) > 20 && road.axis === 0
            ? along + (laneCoordinate - access[laneAxis]) * delta[road.axis] / delta[laneAxis]
            : along;

        const accessId = slot.id + "-access";
        const targetId = slot.id + "-center";
        nodes[accessId] = access;
        nodes[targetId] = center;
        add(accessId, targetId, "parking_entry");
        slots.push({ ...slot, access: accessId, target: targetId });
        road.accesses.push({ position, accessId });
    }

    let end = "ENTRY";
    for (const [index, { axis, points, accesses }] of lanes.entries()) {
        const direction = Math.sign(points.at(-1)[axis] - points[0][axis]);
        const anchors = points.map((point, i) => ({ id: "L" + index + "-" + i, point, position: point[axis] }));
        const [first, last] = [points[0][axis], points.at(-1)[axis]].sort((a, b) => a - b);

        for (const { position, accessId } of accesses) {
            // Keep the approach attached to the drivable part of the aisle.
            const coordinate = Math.min(last - 1, Math.max(first + 1, position));
            const right = points.findIndex((point) => (point[axis] - coordinate) * direction > 0);
            const a = points[right - 1];
            const b = points[right];
            const fraction = (coordinate - a[axis]) / (b[axis] - a[axis]);
            const point = a.map((value, i) => value + fraction * (b[i] - value));
            anchors.push({ id: accessId + "-lane", position: coordinate, point, accessId });
        }

        for (const { id, point, accessId } of anchors.sort((a, b) => direction * (a.position - b.position))) {
            if (nodes[end][0] !== point[0] || nodes[end][1] !== point[1]) {
                nodes[id] = point;
                add(end, id, end === "ENTRY" ? "entrance" : "road");
                end = id;
            }
            if (accessId) add(end, accessId, "parking_access");
        }
    }

    return { nodes, edges, slots };
};
