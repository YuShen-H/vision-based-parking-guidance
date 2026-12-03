"use strict";

const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
for (const file of ["site-data", "layout", "routing", "snapshot", "recommendation"]) require("./" + file);

const site = globalThis.parkingSite;
const layout = buildParkingLayout(site);
const { nodes, edges, slots } = layout;
const solve = createParkingRouter(layout);
const states = Object.fromEntries(slots.map(({ id, occupancy }) => [id, occupancy]));
const guidance = createParkingGuidance(layout, states);
const empty = slots.filter(({ id }) => states[id] === "empty");

assert.equal(slots.length, 39);
assert.equal(new Set(slots.map(({ id }) => id)).size, 39);
assert.equal(empty.length, 11);
assert.equal(slots.filter(({ id }) => states[id] === "occupied").length, 28);
for (const [filename, hash, { width, height }] of [
    [site.image, site.bevSha256, site.imageBounds], [site.reference, site.referenceSha256, site],
]) {
    const bytes = readFileSync(join(__dirname, filename));
    assert.equal(createHash("sha256").update(bytes).digest("hex"), hash);
    assert.deepEqual([bytes.readUInt32BE(16), bytes.readUInt32BE(20)], [width, height]);
}
const { x, y, width, height } = site.imageBounds;
assert.ok(x >= 0 && y >= 0 && width > 0 && height > 0 && x + width <= site.width && y + height <= site.height);
assert.ok([...Object.values(nodes), ...slots.flatMap(({ quad }) => quad)].every(([px, py]) => (
    px >= x && px < x + width && py >= y && py < y + height
)));

// An independent Bellman–Ford pass audits the A* weights.
const distance = Object.fromEntries(Object.keys(nodes).map((id) => [id, Infinity]));
distance.ENTRY = 0;
for (let i = 1; i < Object.keys(nodes).length; i++) {
    for (const edge of edges) distance[edge.to] = Math.min(distance[edge.to], distance[edge.from] + edge.distance);
}
const directed = new Map(edges.map((edge) => [edge.from + "/" + edge.to, edge]));
assert.equal(directed.size, edges.length);
for (const slot of slots) {
    const route = solve(slot.id);
    assert.ok(route, slot.id);
    assert.equal(route.nodeIds[0], "ENTRY");
    assert.deepEqual(route.nodeIds.slice(-2), [slot.access, slot.target]);
    const steps = route.nodeIds.slice(1).map((to, i) => directed.get(route.nodeIds[i] + "/" + to));
    assert.ok(steps.slice(0, -2).every(({ kind }) => kind === "road" || kind === "entrance"));
    assert.deepEqual(steps.slice(-2).map(({ kind }) => kind), ["parking_access", "parking_entry"]);
    assert.ok(Math.abs(route.distance - distance[slot.target]) < 1e-8, slot.id);
    assert.equal(Boolean(guidance.route(slot.id)), slot.occupancy === "empty");
}
const shortest = Math.min(...empty.map((slot) => solve(slot.id).distance));
assert.equal(guidance.nearest().distance, shortest);

// Check the full line segment against the interior of each convex polygon.
const signedDepth = ([ax, ay], [bx, by], [x, y]) => (
    ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / Math.hypot(bx - ax, by - ay)
);
function intersectsInterior(start, end, quad) {
    let low = 0;
    let high = 1;
    for (let i = 0; i < quad.length; i++) {
        const edge = [quad[i], quad[(i + 1) % quad.length]];
        const from = signedDepth(...edge, start) - .5;
        const to = signedDepth(...edge, end) - .5;
        if (from <= 0 && to <= 0) return false;
        if (from <= 0) low = Math.max(low, -from / (to - from));
        if (to <= 0) high = Math.min(high, from / (from - to));
    }
    return low < high;
}
const reserved = [
    { id: "yellow hatching", quad: [[1408, 358], [1527, 358], [1580, 865], [1440, 866]] },
    { id: "accessible area", quad: [[28, 344], [96, 345], [103, 561], [33, 561]] },
];
for (const edge of edges) {
    for (const obstacle of [...slots, ...reserved]) {
        if (edge.kind === "parking_entry" && edge.to === obstacle.target) continue;
        assert.ok(!intersectsInterior(nodes[edge.from], nodes[edge.to], obstacle.quad),
            edge.from + " → " + edge.to + " intrudes on " + obstacle.id);
    }
}

assert.deepEqual(readParkingSnapshot([{ image: "test.png", slots }], site), states);
const croppedSlots = slots.map(({ quad, occupancy }) => ({
    quad: quad.map(([px, py]) => [px - x, py - y]), occupancy,
}));
assert.deepEqual(readParkingSnapshot({ width, height, slots: croppedSlots }, site), states);
assert.throws(() => readParkingSnapshot({ width, height: site.height, slots: [] }, site));
const [first, second] = empty;
const updated = readParkingSnapshot({ slots: [
    { quad: first.quad.slice().reverse(), occupancy: "occupied" },
    { quad: second.quad, occupancy: "empty" },
    { quad: second.quad, occupancy: "occupied" },
    { quad: empty[2].quad, occupancy: "" },
] }, site);
assert.equal(updated[first.id], "occupied");
assert.equal(updated[second.id], "unknown");
assert.equal(Object.values(updated).filter((state) => state === "unknown").length, 38);
assert.equal(createParkingGuidance(layout, updated).nearest(), null);
assert.throws(() => readParkingSnapshot({ width: 1280, slots: [] }, site));
assert.throws(() => readParkingSnapshot({ slots: [{ quad: [[1, 1], [10, 1], [10, 8], [1, 8]] }] }, site));
assert.throws(() => readParkingSnapshot({ slots: [{ quad: [[0, 0], [0, 0], [0, 0], [0, 0]] }] }, site));
const candidates = [
    ["route", undefined, "N01"],
    ["entrance", nodes.ENTRY, "M01"],
    ...parkingBuildingEntrances.map(({ point }, index) => ["building", point, ["N12", "N13", "N01"][index]]),
];
for (const [criterion, point, expected] of candidates) {
    const best = recommendParkingSlot(layout, guidance, criterion, point);
    const rankedDistances = empty.map((slot) => {
        if (criterion === "route") return distance[slot.target];
        const [x, y] = nodes[slot.target];
        return Math.hypot(x - point[0], y - point[1]);
    });
    assert.equal(best.slotId, expected);
    assert.ok(Math.abs(best.distance - Math.min(...rankedDistances)) < 1e-8);
    assert.equal(best.routeDistance, guidance.route(expected).distance);
}

const noVacancies = createParkingGuidance(layout, updated);
for (const [criterion, point] of candidates) {
    assert.equal(recommendParkingSlot(layout, noVacancies, criterion, point), null);
}
assert.equal(recommendParkingSlot(layout, guidance, "building"), null);

const firstUnavailable = createParkingGuidance(layout, { ...states, N01: "occupied", M01: "unknown" });
assert.equal(recommendParkingSlot(layout, firstUnavailable, "route").slotId, "N02");
assert.notEqual(recommendParkingSlot(layout, firstUnavailable, "entrance").slotId, "M01");

const blockedLayout = { ...layout, edges: edges.filter(({ to }) => to !== "N01-access") };
const blockedGuidance = createParkingGuidance(blockedLayout, states);
assert.equal(blockedGuidance.route("N01"), null);
assert.equal(recommendParkingSlot(blockedLayout, blockedGuidance, "route").slotId, "M01");

console.log("Verified 39 bays, 11 routes, JSON import, and all three recommendation criteria.");
