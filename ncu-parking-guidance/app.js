"use strict";

const site = globalThis.parkingSite;
const layout = globalThis.buildParkingLayout(site);
const original = Object.fromEntries(site.slots.map(({ id, occupancy }) => [id, occupancy]));
const names = { empty: "空位", occupied: "已占用", unknown: "未知" };
const get = (id) => document.getElementById(id);
const map = get("map");
const image = get("map-image");
const overlay = get("map-overlay");
const slotLayer = get("slot-overlay");
const routeLayer = get("route-overlay");
const select = get("slot-select");
const destination = get("destination-marker");
const file = get("predictions-file");
const nearest = get("nearest");
const restore = get("restore");
const summary = get("snapshot-status");
const slots = new Map(site.slots.map((slot) => [slot.id, slot]));
const polygons = new Map();
let states = original;
let guidance;
let selected = "";

function svg(tag, attributes) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    return element;
}

function position(element, [x, y]) {
    element.style.left = (100 * x / site.width) + "%";
    element.style.top = (100 * y / site.height) + "%";
}

map.style.setProperty("--map-ratio", site.width / site.height);
overlay.setAttribute("viewBox", "0 0 " + site.width + " " + site.height);
position(get("entry-marker"), layout.nodes.ENTRY);
image.addEventListener("error", () => {
    map.hidden = true;
    get("map-error").hidden = false;
});
image.src = site.image;

for (const slot of site.slots) {
    const outline = svg("polygon", { points: slot.quad.map((point) => point.join(",")).join(" "), class: "slot-shape" });
    const title = svg("title", {});
    outline.append(title);
    outline.addEventListener("click", () => choose(slot.id));
    slotLayer.append(outline);
    polygons.set(slot.id, { outline, title });
}

function renderSnapshot() {
    guidance = globalThis.createParkingGuidance(layout, states);
    select.replaceChildren(new Option("請選擇車格", ""));
    const groups = new Map();
    const counts = { empty: 0, occupied: 0, unknown: 0 };
    for (const slot of site.slots) {
        const state = states[slot.id];
        const label = slot.id + " · " + names[state];
        const { outline, title } = polygons.get(slot.id);
        outline.dataset.state = state;
        title.textContent = label;
        counts[state]++;
        if (!groups.has(slot.row)) {
            const group = document.createElement("optgroup");
            group.label = slot.row;
            groups.set(slot.row, group);
            select.append(group);
        }
        groups.get(slot.row).append(new Option(label, slot.id));
    }
    for (const [state, value] of Object.entries(counts)) get(state + "-count").textContent = value;
    nearest.disabled = !guidance.nearest();
    restore.hidden = states === original;
    choose(selected);
}

function writeStatus(tone, state, title, detail) {
    const chip = get("route-status");
    chip.dataset.state = tone;
    chip.textContent = state;
    get("route-title").textContent = title;
    get("route-detail").textContent = detail;
}

function choose(id) {
    if (selected) polygons.get(selected).outline.dataset.selected = "false";
    selected = slots.has(id) ? id : "";
    select.value = selected;
    get("clear-route").disabled = !selected;
    if (selected) polygons.get(selected).outline.dataset.selected = "true";
    const state = states[selected];
    const route = guidance.route(selected);
    drawRoute(route);
    destination.hidden = !route;
    get("route-start").hidden = !route;
    get("route-distance").hidden = !route;

    if (route) {
        const end = route.points.at(-1);
        position(destination, end);
        destination.textContent = selected;
        get("distance-value").textContent = Math.round(route.distance).toLocaleString("zh-TW");
        writeStatus("ready", "已規劃", "前往 " + selected, "沿單向車道前往車格，路線終點位於格內。");
    } else if (state === "occupied") {
        writeStatus("blocked", "已占用", selected, "請選擇地圖上標示的空位。");
    } else if (state === "unknown") {
        writeStatus("blocked", "未知", selected, "目前無法確認車格為空位。");
    } else if (state === "empty") {
        writeStatus("blocked", "無可達路線", selected, "目前的車道圖沒有到這個車格的路線。");
    } else {
        writeStatus("idle", "待選位", "選擇一個空位", "起點設在俯視圖左側車道。");
    }
}

function drawRoute(route) {
    routeLayer.replaceChildren();
    if (!route) return;
    const points = route.points.map((p) => p.join(",")).join(" ");
    routeLayer.append(svg("polyline", { points, class: "route-shadow" }), svg("polyline", { points, class: "route-line" }));
    let elapsed = 0;
    let next = 60;
    for (let i = 1; i < route.points.length; i++) {
        const [x, y] = route.points[i - 1];
        const [endX, endY] = route.points[i];
        const dx = endX - x;
        const dy = endY - y;
        const length = Math.hypot(dx, dy);
        while (next < elapsed + length) {
            const fraction = (next - elapsed) / length;
            if (fraction * length > 9 && (1 - fraction) * length > 9) {
                const turn = Math.atan2(dy, dx) * 180 / Math.PI;
                const transform = "translate(" + (x + fraction * dx) + "," + (y + fraction * dy) + ") rotate(" + turn + ")";
                routeLayer.append(svg("path", { d: "M-7 -6 L1 0 L-7 6", class: "route-arrow", transform }));
            }
            next += 67;
        }
        elapsed += length;
    }
    for (const [x, y] of [route.points[0], route.points.at(-1)]) {
        routeLayer.append(svg("circle", { cx: x, cy: y, r: 9, class: "route-dot" }));
    }
}

select.addEventListener("change", () => choose(select.value));
get("clear-route").addEventListener("click", () => {
    choose("");
    select.focus();
});
nearest.addEventListener("click", () => {
    const best = guidance.nearest();
    if (best) choose(best.slotId);
});

const importButton = get("import-trigger");
importButton.addEventListener("click", () => file.click());
file.addEventListener("change", async () => {
    const [picked] = file.files;
    if (!picked) return;
    importButton.disabled = true;
    restore.disabled = true;
    try {
        if (picked.size > 2_000_000) throw new Error("請使用 2 MB 以內的單張辨識 JSON。");
        const payload = JSON.parse((await picked.text()).replace(/^\uFEFF/, ""));
        states = globalThis.readParkingSnapshot(payload, site);
        renderSnapshot();
        summary.dataset.kind = "normal";
        summary.textContent = "已匯入 " + picked.name + "。此更新只套用在目前頁面。";
    } catch (error) {
        summary.dataset.kind = "error";
        summary.textContent = error instanceof SyntaxError ? "匯入失敗。檔案內容不是有效的 JSON。" : error.message;
    } finally {
        file.value = "";
        importButton.disabled = false;
        restore.disabled = false;
    }
});

restore.addEventListener("click", () => {
    states = original;
    renderSnapshot();
    summary.dataset.kind = "normal";
    summary.textContent = "已還原隊友提供的離線占用快照。";
    importButton.focus();
});
renderSnapshot();
