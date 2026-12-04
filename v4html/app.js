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
const schematic = get("site-schematic");
const routeStart = get("route-start");
const routeLayer = get("route-overlay");
const select = get("slot-select");
const destination = get("destination-marker");
const focusTarget = get("focus-target");
const demoPixelsPerSecond = 50;
const file = get("predictions-file");
const nearest = get("nearest");
const restore = get("restore");
const criterion = get("recommendation-criterion");
const buildingSelect = get("building-select");
const buildings = globalThis.parkingBuildingEntrances;
const buildingMarkers = new Map();
const formatDistance = (distance) => Math.round(distance).toLocaleString("zh-TW");
const summary = get("snapshot-status");
const slots = new Map(site.slots.map((slot) => [slot.id, slot]));
const polygons = new Map();
const liveSettings = get("live-settings");
const cloudApi = liveSettings ? globalThis.parkingCloudApi() : null;
let states = original;
let guidance;
let selected = "";
let live;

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
if (image) {
    image.addEventListener("error", () => {
        map.hidden = true;
        get("map-error").hidden = false;
    });
    image.src = site.image;
}
if (schematic) globalThis.drawParkingSchematic(schematic, layout, svg, globalThis.parkingCurvePath);

for (const slot of site.slots) {
    let entry;
    if (schematic) {
        entry = globalThis.createSchematicSlot(slot, svg, Boolean(focusTarget));
    } else {
        const outline = svg("polygon", { points: slot.quad.map((point) => point.join(",")).join(" "), class: "slot-shape" });
        const title = svg("title", {});
        outline.append(title);
        entry = { outline, title };
    }
    entry.outline.addEventListener("click", () => choose(slot.id));
    slotLayer.append(entry.outline);
    polygons.set(slot.id, entry);
}

function renderSnapshot(reroute = false, preserveRoute = false) {
    const activeRoute = guidance?.route(selected);
    const target = reroute && activeRoute ? selected : "";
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
    if (criterion) updateRecommendationControls();
    restore.hidden = states === original;
    if (target && !guidance.route(target)) {
        rerouteFrom(target);
        return;
    }
    if (preserveRoute && activeRoute && guidance.route(selected)) {
        select.value = selected;
        return;
    }
    choose(selected);
}

function rerouteFrom(target) {
    const cause = states[target] === "occupied" ? target + " 已被占用" : target + " 的狀態待確認";
    const replacement = recommendedSlot();
    if (replacement) {
        choose(replacement.slotId, cause + "，已改導至 " + replacement.slotId + "。", "已改道");
    } else {
        choose("");
        writeStatus("blocked", "暫停導引", "目前無可達空位", cause + "，目前沒有可確認的替代空位。");
    }
}

function writeStatus(tone, state, title, detail) {
    const chip = get("route-status");
    chip.dataset.state = tone;
    chip.textContent = state;
    get("route-title").textContent = title;
    get("route-detail").textContent = detail;
}

function choose(id, reason = "", readyLabel = reason ? "已推薦" : "已規劃") {
    if (selected) polygons.get(selected).outline.dataset.selected = "false";
    selected = slots.has(id) ? id : "";
    select.value = selected;
    live?.renderControls();
    get("clear-route").disabled = !selected;
    if (selected) polygons.get(selected).outline.dataset.selected = "true";
    const state = states[selected];
    const route = guidance.route(selected);
    drawRoute(route);
    if (destination) destination.hidden = !route;
    if (focusTarget) updateDestinationFocus(route);
    if (routeStart) routeStart.hidden = !route;
    get("route-distance").hidden = !route;

    if (route) {
        const end = route.points.at(-1);
        if (destination) {
            position(destination, end);
            destination.textContent = selected;
        }
        get("distance-value").textContent = formatDistance(route.distance);
        writeStatus("ready", readyLabel, "前往 " + selected,
            reason || "沿單向車道前往車格，路線終點位於格內。");
    } else if (state === "occupied") {
        writeStatus("blocked", "已占用", selected, "請選擇地圖上標示的空位。");
    } else if (state === "unknown") {
        writeStatus("blocked", "未知", selected, "目前無法確認車格為空位。");
    } else if (state === "empty") {
        writeStatus("blocked", "無可達路線", selected, "目前的車道圖沒有到這個車格的路線。");
    } else {
        writeStatus("idle", "待選位", "選擇一個空位", "起點標在地圖左側。");
    }
}

function updateDestinationFocus(route) {
    const slot = slots.get(selected);
    focusTarget.textContent = slot?.id ?? "—";
    focusTarget.dataset.active = String(Boolean(route));
    const meta = get("focus-meta");
    if (!slot) {
        meta.textContent = "選擇空位以規劃路線";
        return;
    }
    const row = site.slots.filter((item) => item.row === slot.row);
    const location = slot.id.startsWith("E") ? slot.row
        : slot.row + (slot === row.at(-1) ? "最右" : slot === row[0] ? "最左" : "");
    const seconds = route && Math.max(1, Math.round(route.distance / demoPixelsPerSecond));
    meta.textContent = route ? location + "・約 " + seconds + " 秒" : location;
    if (route) meta.title = "示意估時，以每秒 50 圖面像素計算";
    else meta.removeAttribute("title");
}

function drawRoute(route) {
    routeLayer.replaceChildren();
    if (!route) return;
    if (globalThis.drawPolishedParkingRoute) {
        globalThis.drawPolishedParkingRoute(routeLayer, route, site, svg);
        return;
    }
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
    (focusTarget ? nearest : select).focus();
});
const recommendationHelp = {
    route: "依示意圖上單向車道的行車路線長度排序。",
    entrance: "依入口與車格中心的直線距離排序。",
    building: "依車格到建築入口的直線距離排序。入口位置為示意。",
};

function updateRecommendationControls() {
    const showBuilding = criterion.value === "building";
    get("building-field").hidden = !showBuilding;
    for (const [id, marker] of buildingMarkers) {
        marker.dataset.active = String(showBuilding && id === buildingSelect.value);
    }
    get("recommendation-help").textContent = nearest.disabled
        ? "目前沒有可到達的空位。"
        : recommendationHelp[criterion.value];
}

if (criterion) {
    const markers = get("building-markers");
    for (const building of buildings) {
        buildingSelect.add(new Option(building.label, building.id));
        const marker = document.createElement("span");
        marker.className = "building-marker";
        marker.dataset.side = building.id;
        const label = document.createElement("span");
        label.className = "building-marker-label";
        label.textContent = building.label;
        marker.append(label);
        position(marker, building.point);
        markers.append(marker);
        buildingMarkers.set(building.id, marker);
    }
    for (const field of [criterion, buildingSelect]) {
        field.addEventListener("change", () => {
            updateRecommendationControls();
            choose(selected);
        });
    }
}

function recommendedSlot(candidateGuidance = guidance) {
    if (!criterion) return candidateGuidance.nearest();
    const building = buildings.find(({ id }) => id === buildingSelect.value);
    return globalThis.recommendParkingSlot(layout, candidateGuidance, criterion.value, building?.point);
}

nearest.addEventListener("click", () => {
    const best = recommendedSlot();
    if (!best) return;
    if (!criterion) {
        choose(best.slotId);
        return;
    }

    const building = buildings.find(({ id }) => id === buildingSelect.value);
    const directDistance = formatDistance(best.distance) + " px";
    const reasons = {
        route: "可到達的空位中，這一格的行車路徑最短。",
        entrance: "距離停車場入口最近，直線距離 " + directDistance + "。",
        building: "距離" + building?.label + "最近，直線距離 " + directDistance + "。",
    };
    choose(best.slotId, reasons[criterion.value]);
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
        if (get("local-snapshot-controls")?.hidden) return;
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
if (focusTarget) {
    criterion.value = "building";
    buildingSelect.value = "east";
}
renderSnapshot();
if (focusTarget && !cloudApi && !nearest.disabled) nearest.click();
if (liveSettings) {
    live = globalThis.connectParkingLive(site, cloudApi, applyLiveSnapshot, () => selected);
}

function applyLiveSnapshot(next, reroute, current, previous) {
    const nextStates = next ?? original;
    const target = current.demoTarget;
    const initialDestination = current.demoDestination === undefined ? target : current.demoDestination;
    const previousTargetState = previous.demoTarget === target && previous.demoDestination === current.demoDestination
        ? previous.states?.[target] : undefined;
    const starting = target && nextStates[target] === "empty" && previous.revision !== current.revision;
    const arriving = target && nextStates[target] === "occupied" && previousTargetState !== "occupied";
    const destinationAtArrival = previousTargetState === "empty" ? selected : initialDestination ?? "";
    const needsReroute = arriving && destinationAtArrival === target;
    const changed = site.slots.some(({ id }) => states[id] !== nextStates[id]);
    states = nextStates;
    if (changed) renderSnapshot(reroute && !starting && !arriving, arriving && !needsReroute);
    if (starting && (initialDestination ?? "") !== selected) choose(initialDestination);
    if (needsReroute) rerouteFrom(target);
    else if (arriving && destinationAtArrival !== selected) choose(destinationAtArrival);
    if (starting || arriving || previous.demoTarget !== target) {
        renderDemo(target, nextStates[target] === "occupied", previous, needsReroute);
    }
    restore.hidden = states === original;
}

function renderDemo(target, occupied, previous, rerouted) {
    const story = get("demo-story");
    const layer = get("demo-overlay");
    layer.replaceChildren();
    if (previous.demoTarget) delete polygons.get(previous.demoTarget).outline.dataset.demoOccupied;
    story.hidden = !target;
    get("demo-intro").hidden = Boolean(target);
    if (!target) return;

    story.dataset.phase = occupied ? "arrived" : "before";
    get("demo-origin-label").textContent = occupied ? "已模擬占用" : "模擬占用車格";
    get("demo-origin-slot").textContent = target;
    const destination = guidance.route(selected) ? selected : "";
    get("demo-destination-label").textContent = rerouted ? "改道結果"
        : (occupied && destination ? "維持目的地" : "目前目的車格");
    get("demo-destination-slot").textContent = destination || (rerouted ? "暫停導引" : "未選位");

    if (!occupied) return;
    polygons.get(target).outline.dataset.demoOccupied = "true";
    const bay = layout.slots.find(({ id }) => id === target);
    const arrival = previous.demoTarget === target && previous.states[target] === "empty";
    drawDemoCar(layer, bay, arrival);
}

function drawDemoCar(layer, bay, arrival) {
    const start = layout.nodes[bay.access];
    const end = layout.nodes[bay.target];
    const angle = Math.atan2(end[1] - start[1], end[0] - start[0]) * 180 / Math.PI;
    const marker = svg("g", { transform: "translate(" + end.join(" ") + ")" });
    const car = svg("g", { class: "demo-car", transform: "rotate(" + angle + ")" });
    car.append(
        svg("rect", { x: -30, y: -16, width: 60, height: 32, rx: 8, class: "demo-car-body" }),
        svg("path", { d: "M-16-9h22l8 4v10l-8 4h-22z", class: "demo-car-windows" }),
        svg("path", { d: "M22-9v4m0 10v4", class: "demo-car-lights" }),
    );
    marker.append(car);
    if (arrival && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        marker.append(svg("animateTransform", {
            attributeName: "transform", type: "translate", from: start.join(" "), to: end.join(" "),
            dur: ".9s", fill: "freeze",
        }));
    }
    layer.append(marker);
}
