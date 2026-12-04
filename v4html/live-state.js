"use strict";

(() => {
    const freshnessMs = 120_000;
    const validStates = new Set(["empty", "occupied", "unknown"]);
    const blank = Object.freeze({ revision: 0, source: null, observedAt: null, states: null });

    function invalid(message, status = 400) {
        return Object.assign(new Error(message), { status });
    }

    function create(site) {
        const baseline = Object.freeze(Object.fromEntries(site.slots.map(({ id, occupancy }) => [id, occupancy])));
        const unknown = Object.freeze(Object.fromEntries(site.slots.map(({ id }) => [id, "unknown"])));
        const ids = Object.keys(baseline);
        const validMap = (states) => states && Object.keys(states).length === ids.length
            && ids.every((id) => Object.hasOwn(states, id) && validStates.has(states[id]));

        function valid(snapshot) {
            if (!snapshot || !Number.isSafeInteger(snapshot.revision) || snapshot.revision < 0) return false;
            if (snapshot.revision === 0) {
                return snapshot.source === null && snapshot.observedAt === null && snapshot.states === null
                    && snapshot.demoTarget === undefined && snapshot.demoDestination === undefined;
            }
            return ["demo", "recognition"].includes(snapshot.source)
                && Number.isSafeInteger(snapshot.observedAt) && snapshot.observedAt >= 0
                && validMap(snapshot.states)
                && (snapshot.demoTarget === undefined
                    || (snapshot.source === "demo" && isDemoTarget(snapshot.demoTarget)))
                && (snapshot.demoDestination === undefined || (snapshot.demoTarget !== undefined
                    && (snapshot.demoDestination === null || isDemoTarget(snapshot.demoDestination))));
        }

        function isDemoTarget(id) {
            return typeof id === "string" && Object.hasOwn(baseline, id) && baseline[id] === "empty";
        }

        function visible(snapshot, now = Date.now()) {
            if (snapshot.source === "demo") return snapshot.states;
            if (snapshot.source === "recognition" && now < snapshot.observedAt + freshnessMs) return snapshot.states;
            return unknown;
        }

        function update(previous, change, now = Date.now()) {
            const revision = previous.revision + 1;
            if (change?.action === "demo-reset") {
                const snapshot = { source: "demo", observedAt: now, revision, states: baseline };
                if (change.slotId !== undefined) {
                    if (!isDemoTarget(change.slotId)) throw invalid("請選擇展示快照中的空位。");
                    snapshot.demoTarget = change.slotId;
                }
                if (change.destinationId !== undefined) {
                    if (!snapshot.demoTarget || (change.destinationId !== null && !isDemoTarget(change.destinationId))) {
                        throw invalid("目的車格須為展示快照中的空位。");
                    }
                    snapshot.demoDestination = change.destinationId;
                }
                return snapshot;
            }
            if (change?.action === "demo-occupy") {
                if (typeof change.slotId !== "string" || !Object.hasOwn(baseline, change.slotId)) {
                    throw invalid("找不到這個車格。");
                }
                if (previous.source !== "demo") throw invalid("請先載入展示快照。", 409);
                if (change.expectedRevision !== undefined && (change.expectedRevision !== previous.revision
                    || change.slotId !== previous.demoTarget)) {
                    throw invalid("展示快照已更新，請重新播放。", 409);
                }
                if (previous.states[change.slotId] !== "empty") throw invalid("車位已更新，請重新選位。", 409);
                const states = { ...previous.states, [change.slotId]: "occupied" };
                return { ...previous, observedAt: now, revision, states };
            }
            if (change?.action === "recognition") {
                const { observedAt, states } = change;
                if (!Number.isSafeInteger(observedAt) || observedAt < 0 || observedAt > now + 30_000) {
                    throw invalid("請提供正確的影像採集時間 observedAt（Unix 毫秒）。");
                }
                if (observedAt + freshnessMs <= now) throw invalid("辨識結果已超過 120 秒，請發布新的影像結果。");
                if (!validMap(states)) throw invalid("辨識結果缺少有效的車格狀態。");
                if (previous.source === "recognition" && previous.observedAt >= observedAt) {
                    throw invalid("已有相同時間或更新的辨識結果。", 409);
                }
                return { source: "recognition", observedAt, revision, states };
            }
            throw invalid("請指定有效的車位更新操作。");
        }

        return { baseline, blank, freshnessMs, update, valid, visible };
    }

    if (typeof module === "object" && module.exports) module.exports = { create };
    else globalThis.parkingLiveState = { create };
})();
