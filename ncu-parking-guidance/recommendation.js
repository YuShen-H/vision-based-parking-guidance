"use strict";

globalThis.parkingBuildingEntrances = Object.freeze([
    { id: "north", label: "北側建築入口", point: [1110, 32] },
    { id: "east", label: "東側建築入口", point: [1748, 422] },
    { id: "west", label: "西側建築入口", point: [71, 313] },
]);

globalThis.recommendParkingSlot = function recommendParkingSlot(layout, guidance, criterion, buildingPoint) {
    if (!["route", "entrance", "building"].includes(criterion)) return null;
    if (criterion === "building" && (
        !Array.isArray(buildingPoint) || buildingPoint.length !== 2 || !buildingPoint.every(Number.isFinite)
    )) return null;
    const reference = criterion === "building" ? buildingPoint : layout.nodes.ENTRY;

    let best = null;
    for (const slot of layout.slots) {
        // The shared guidance API filters occupied, unknown and unreachable slots.
        const route = guidance.route(slot.id);
        if (!route) continue;
        const [x, y] = layout.nodes[slot.target];
        const distance = criterion === "route" ? route.distance : Math.hypot(x - reference[0], y - reference[1]);
        const result = { slotId: slot.id, distance, routeDistance: route.distance };
        if (!best || distance < best.distance || (distance === best.distance && (
            route.distance < best.routeDistance || (route.distance === best.routeDistance && slot.id < best.slotId)
        ))) best = result;
    }
    return best;
};
