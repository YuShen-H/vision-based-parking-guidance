"use strict";

(() => {
    const validStates = new Set(["empty", "occupied", "unknown"]);
    const centerOf = (quad) => [0, 1].map((axis) => quad.reduce((sum, p) => sum + p[axis], 0) / 4);
    const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    const area = (polygon) => Math.abs(polygon.reduce((sum, p, index) => {
        const q = polygon[(index + 1) % polygon.length];
        return sum + p[0] * q[1] - p[1] * q[0];
    }, 0)) / 2;

    function normalize(quad, { width, height }) {
        if (!Array.isArray(quad) || quad.length !== 4 || quad.some((point) => (
            !Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)
            || point[0] < 0 || point[0] > width || point[1] < 0 || point[1] > height
        ))) throw new Error("車格四角須為俯視圖範圍內的像素座標。");
        const [x, y] = centerOf(quad);
        const corners = [...quad].sort((a, b) => (
            Math.atan2(a[1] - y, a[0] - x) - Math.atan2(b[1] - y, b[0] - x)
        ));
        if (corners.some((p, i) => cross(p, corners[(i + 1) % 4], corners[(i + 2) % 4]) < 1)) {
            throw new Error("車格四角須形成凸四邊形。");
        }
        return corners;
    }

    function clip(subject, bounds) {
        let polygon = subject;
        for (let i = 0; i < bounds.length && polygon.length; i++) {
            const a = bounds[i];
            const b = bounds[(i + 1) % bounds.length];
            const input = polygon;
            polygon = [];
            for (let j = 0; j < input.length; j++) {
                const p = input[j];
                const q = input[(j + 1) % input.length];
                const d1 = cross(a, b, p);
                const d2 = cross(a, b, q);
                if (d1 >= 0) polygon.push(p);
                if ((d1 < 0) !== (d2 < 0)) {
                    const t = d1 / (d1 - d2);
                    polygon.push(p.map((value, axis) => value + t * (q[axis] - value)));
                }
            }
        }
        return polygon;
    }

    globalThis.readParkingSnapshot = function readParkingSnapshot(payload, site) {
        let record = payload;
        if (Array.isArray(payload)) {
            if (payload.length !== 1) throw new Error("請匯入只含一張俯視圖的 predictions.json。");
            [record] = payload;
        }
        if (!record || typeof record !== "object" || !Array.isArray(record.slots)) {
            throw new Error("需要使用本場地俯視圖座標的辨識 JSON。");
        }
        const { width, height } = record;
        const imageBounds = site.imageBounds;
        const usesCroppedImage = imageBounds && (width === imageBounds.width || height === imageBounds.height);
        const bounds = usesCroppedImage ? imageBounds : site;
        if ((width !== undefined && width !== bounds.width) || (height !== undefined && height !== bounds.height)) {
            throw new Error("需要使用本場地俯視圖座標的辨識 JSON。");
        }
        if (record.slots.length > 500) throw new Error("這份檔案的車格數超過匯入上限。");

        const targets = site.slots.map((slot) => ({ ...slot, polygon: normalize(slot.quad, site) }));
        const votes = new Map(targets.map(({ id }) => [id, new Set()]));
        let matched = 0;
        for (const detection of record.slots) {
            if (!detection || typeof detection !== "object") throw new Error("辨識項目格式不正確。");
            const quad = normalize(detection.quad, bounds);
            const polygon = usesCroppedImage ? quad.map(([x, y]) => [x + imageBounds.x, y + imageBounds.y]) : quad;
            const state = detection.occupancy === "" ? "unknown" : (detection.occupancy ?? "unknown");
            if (!validStates.has(state)) throw new Error("車格狀態須為 empty、occupied 或 unknown。");
            const size = area(polygon);
            const ranked = targets.map(({ id, polygon: target }) => {
                const common = area(clip(polygon, target));
                return { id, overlap: common / (size + area(target) - common) };
            }).sort((a, b) => b.overlap - a.overlap);
            const [first, second] = ranked;
            if (first.overlap < .5) continue;
            matched++;
            if (first.overlap - second.overlap < .08) {
                votes.get(first.id).add("unknown");
                votes.get(second.id).add("unknown");
            } else {
                votes.get(first.id).add(state);
            }
        }
        if (record.slots.length && !matched) {
            throw new Error("辨識框未能對應本場地，請確認使用同一張俯視底圖。");
        }

        return Object.fromEntries(targets.map(({ id }) => {
            const observed = votes.get(id);
            return [id, observed.size === 1 ? [...observed][0] : "unknown"];
        }));
    };

    globalThis.createParkingGuidance = function createParkingGuidance(layout, states) {
        const solve = globalThis.createParkingRouter(layout);
        const route = (slotId) => states[slotId] === "empty" ? solve(slotId) : null;
        const nearest = () => {
            let best = null;
            for (const slot of layout.slots) {
                const candidate = route(slot.id);
                if (candidate && (!best || candidate.distance < best.distance)) {
                    best = { slotId: slot.id, distance: candidate.distance };
                }
            }
            return best;
        };
        return { route, nearest };
    };
})();
