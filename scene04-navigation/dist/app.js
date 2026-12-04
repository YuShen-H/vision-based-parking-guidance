"use strict";

const data = globalThis.navigationData;
const getRoute = globalThis.createParkingRouter(data);
const get = (id) => document.getElementById(id);
const map = get("map");
const mapImage = get("map-image");
const slotOverlay = get("slot-overlay");
const routeCanvas = get("route-overlay");
const destinationMarker = get("destination-marker");
const sceneSelect = get("scene-select");
const slotSelect = get("slot-select");
const methodSelect = get("method-select");
const clearRoute = get("clear-route");
const routeStatus = get("route-status");
const routeTitle = get("route-title");
const routeDetail = get("route-detail");
const routeDistance = get("route-distance");
const routeColor = "#ffe07b";
const stateLabel = { empty: "空位", occupied: "已占用", unknown: "未知" };

let scene = data.scenes[0];
let selectedSlot = "";
routeCanvas.width = data.width;
routeCanvas.height = data.height;
map.style.setProperty("--map-ratio", data.width / data.height);

const context = routeCanvas.getContext("2d");
const toX = (x) => `${x / data.width * 100}%`;
const toY = (y) => `${y / data.height * 100}%`;
const entry = get("entry-marker");
entry.style.left = toX(data.nodes.ENTRY[0]);
entry.style.top = toY(data.nodes.ENTRY[1]);

const sceneGroups = new Map();
for (const item of data.scenes) {
    if (!item.level) {
        sceneSelect.add(new Option(item.label, item.id));
        continue;
    }
    if (!sceneGroups.has(item.level)) {
        const group = document.createElement("optgroup");
        group.label = item.level;
        sceneSelect.append(group);
        sceneGroups.set(item.level, group);
    }
    sceneGroups.get(item.level).append(new Option(item.label, item.id));
}
if (data.neuralRoutes) {
    get("method-field").hidden = false;
    get("page-description").textContent = `${data.scenes.length} 個模擬場景。選擇辨識為空位的車格，比較從入口出發的 A* 與 Neural A* 路線。`;
}
const slotButtons = new Map();
for (const slot of data.slots) {
    const [left, top, right, bottom] = slot.bounds;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "slot-button";
    button.tabIndex = -1;
    button.dataset.slotId = slot.id;
    button.style.left = toX(left + 1);
    button.style.top = toY(top + 1);
    button.style.width = toX(right - left - 2);
    button.style.height = toY(bottom - top - 2);
    button.addEventListener("click", () => selectSlot(slot.id));
    slotButtons.set(slot.id, button);
    slotOverlay.append(button);
}

function updateMap() {
    get("map-error").hidden = true;
    map.hidden = false;
    mapImage.src = scene.image;
    mapImage.alt = `${scene.label} 的 04 俯視融合圖`;
    get("map-scene").textContent = scene.label;
    updateSlots();
}

function updateSlots() {
    slotSelect.replaceChildren(new Option("請選擇車格", ""));
    const groups = new Map();
    const counts = { empty: 0, occupied: 0, unknown: 0 };

    for (const slot of data.slots) {
        const state = scene.detection[slot.id] ?? "unknown";
        const label = `${slot.id} · ${stateLabel[state]}`;
        counts[state]++;
        if (!groups.has(slot.row)) {
            const group = document.createElement("optgroup");
            group.label = `第 ${slot.row} 排`;
            groups.set(slot.row, group);
            slotSelect.append(group);
        }
        groups.get(slot.row).append(new Option(label, slot.id));
        const button = slotButtons.get(slot.id);
        button.dataset.state = state;
        button.title = label;
        button.setAttribute("aria-label", label);
    }
    for (const [state, count] of Object.entries(counts)) get(`${state}-count`).textContent = count;
    selectSlot(selectedSlot);
}

function selectSlot(slotId) {
    if (selectedSlot) slotButtons.get(selectedSlot).setAttribute("aria-pressed", "false");
    selectedSlot = slotId;
    slotSelect.value = slotId;
    clearRoute.disabled = !slotId;
    if (slotId) slotButtons.get(slotId).setAttribute("aria-pressed", "true");
    const state = slotId ? (scene.detection[slotId] ?? "unknown") : null;
    const useNeural = methodSelect.value === "neural_astar";
    const route = state === "empty" ? routeForSlot(slotId, useNeural) : null;
    get("route-method").textContent = useNeural ? "Neural A* 路線" : "A* 路線";
    drawRoute(route);
    destinationMarker.hidden = !route;
    routeDistance.hidden = !route;
    get("route-start").hidden = !route;

    if (route) {
        const [x, y] = route.points.at(-1);
        destinationMarker.textContent = slotId;
        destinationMarker.style.left = toX(x);
        destinationMarker.style.top = toY(y);
        destinationMarker.dataset.placement = y < 95 ? "below" : "above";
        const difference = useNeural ? route.distance - getRoute(slotId)?.distance : 0;
        const detail = difference > 1e-6
            ? `這條路線比最短路線多 ${difference.toFixed(2)} 場景單位。`
            : "沿地面箭頭行駛，路線終點在車格內。";
        showStatus("ready", useNeural ? "已載入離線路線" : "已找到最短路線", `前往 ${slotId}`, detail);
        get("distance-value").textContent = route.distance.toFixed(2);
    } else if (state === "occupied") {
        showStatus("blocked", "已占用", slotId, "請選擇另一個空位。");
    } else if (state === "unknown") {
        showStatus("blocked", "狀態未知", slotId, "目前無法確認車格為空位。");
    } else if (state === "empty") {
        const detail = useNeural ? "離線評估沒有產生符合車道方向的路線。"
            : "車道資料中沒有從入口前往這一格的路線。";
        showStatus("blocked", "無可達路線", slotId, detail);
    } else {
        showStatus("idle", "待選位", "選擇一個空位", "起點固定在停車場入口。");
    }
}

function routeForSlot(slotId, useNeural) {
    if (!useNeural) return getRoute(slotId);
    const route = data.neuralRoutes?.[slotId];
    return route ? {
        distance: route.distance_world,
        points: route.node_ids.map((nodeId) => data.nodes[nodeId]),
    } : null;
}

function showStatus(state, status, title, detail) {
    routeStatus.dataset.state = state;
    routeStatus.textContent = status;
    routeTitle.textContent = title;
    routeDetail.textContent = detail;
}

function drawArrow(x, y, dx, dy) {
    context.save();
    context.translate(x, y);
    context.rotate(Math.atan2(dy, dx));
    context.beginPath();
    context.moveTo(-7, -7);
    context.lineTo(5, 0);
    context.lineTo(-7, 7);
    context.strokeStyle = "#15221a";
    context.lineWidth = 4;
    context.stroke();
    context.restore();
}

function drawRoute(route) {
    context.clearRect(0, 0, data.width, data.height);
    if (!route) return;
    const { points } = route;
    context.lineJoin = "round";
    context.lineCap = "round";
    context.beginPath();
    context.moveTo(...points[0]);
    for (const point of points.slice(1)) context.lineTo(...point);
    context.strokeStyle = "#15221a";
    context.lineWidth = 15;
    context.stroke();
    context.strokeStyle = routeColor;
    context.lineWidth = 9;
    context.stroke();

    let elapsed = 0;
    let nextArrow = 26;
    for (let index = 1; index < points.length; index++) {
        const [x, y] = points[index - 1];
        const [endX, endY] = points[index];
        const dx = endX - x;
        const dy = endY - y;
        const length = Math.hypot(dx, dy);
        while (length > 0 && nextArrow <= elapsed + length) {
            const fraction = (nextArrow - elapsed) / length;
            if (fraction * length > 11 && (1 - fraction) * length > 11) {
                drawArrow(x + dx * fraction, y + dy * fraction, dx, dy);
            }
            nextArrow += 54;
        }
        elapsed += length;
    }

    const [accessX, accessY] = points.at(-2);
    const [targetX, targetY] = points.at(-1);
    drawArrow((accessX + targetX) / 2, (accessY + targetY) / 2, targetX - accessX, targetY - accessY);
    for (const [x, y] of [points[0], points.at(-1)]) {
        context.beginPath();
        context.arc(x, y, 8, 0, 2 * Math.PI);
        context.fillStyle = "#15221a";
        context.fill();
        context.strokeStyle = routeColor;
        context.lineWidth = 4;
        context.stroke();
    }
}

mapImage.addEventListener("error", () => {
    map.hidden = true;
    get("map-error").hidden = false;
});
sceneSelect.addEventListener("change", () => {
    selectSlot("");
    scene = data.scenes.find((item) => item.id === sceneSelect.value);
    updateMap();
});
slotSelect.addEventListener("change", () => selectSlot(slotSelect.value));
methodSelect.addEventListener("change", () => selectSlot(selectedSlot));
clearRoute.addEventListener("click", () => {
    selectSlot("");
    slotSelect.focus();
});
updateMap();
const startingSlot = data.defaultSlot ?? "R04_S02";
if (scene.detection[startingSlot] === "empty") selectSlot(startingSlot);
