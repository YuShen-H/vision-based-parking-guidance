"use strict";

(() => {
    const pollingMs = 15_000;
    const demoHoldMs = 2_500;
    const storageKey = "ncu-parking-replay-v1";

    globalThis.parkingCloudApi = () => location.pathname.startsWith("/api/demo/")
        ? new URL("/api/parking/", location.origin) : null;

    globalThis.connectParkingLive = function connectParkingLive(site, api, applyStates, getSelectedSlot) {
        const get = (id) => document.getElementById(id);
        const state = globalThis.parkingLiveState.create(site);
        const pill = get("live-pill");
        const status = get("live-status");
        const keyField = get("live-key-field");
        const key = get("live-key");
        const play = get("live-play");
        const exit = get("live-exit");
        const targetSelect = get("demo-slot-select");
        const followSelection = targetSelect.options[0];
        const localControls = get("local-snapshot-controls");
        const time = new Intl.DateTimeFormat("zh-TW", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
        let current = state.blank;
        let connection = "connecting";
        let busy = false;
        let showKey = false;
        let message = "";
        let expiry;

        for (const slot of site.slots) {
            if (slot.occupancy === "empty") targetSelect.add(new Option(slot.id + " · " + slot.row, slot.id));
        }

        function demoChoice() {
            const selected = getSelectedSlot();
            const destinationId = state.baseline[selected] === "empty" ? selected : null;
            return { slotId: targetSelect.value || destinationId, destinationId };
        }

        function renderControls() {
            const demo = current.source === "demo";
            const ready = !api || connection === "push" || connection === "poll";
            const fresh = current.source !== "recognition" || Date.now() < current.observedAt + state.freshnessMs;
            const label = api ? ({
                connecting: "Azure 連線中",
                push: "Azure 即時同步",
                poll: "Azure 定時同步",
                offline: "Azure 連線中斷",
            })[connection] : (demo ? "本機事件重播" : "離線快照");
            pill.dataset.mode = api ? connection : (demo ? "replay" : "local");
            pill.lastElementChild.textContent = label;
            const source = demo ? "展示快照" : "辨識結果";
            const detail = current.source
                ? source + " " + time.format(current.observedAt) + (fresh ? "" : "，已過期")
                : (api ? "等待演示或辨識資料。" : "使用本機測試情境");
            status.textContent = message || detail;
            status.dataset.kind = message ? "error" : "normal";
            const { slotId, destinationId } = demoChoice();
            followSelection.textContent = destinationId
                ? "跟隨目前目的車格（" + destinationId + "）"
                : "跟隨目前目的車格（未選位）";
            play.disabled = busy || !ready || !slotId;
            play.lastElementChild.textContent = busy ? "演示播放中" : (demo ? "再次模擬占用" : "開始模擬占用");
            targetSelect.disabled = busy;
            keyField.hidden = !showKey;
            key.disabled = busy;
            exit.hidden = Boolean(api) || !demo;
            exit.disabled = busy;
            localControls.hidden = Boolean(api) || demo;
        }

        function install(snapshot, reroute = true) {
            clearTimeout(expiry);
            const previous = current;
            current = snapshot;
            applyStates(!api && current.revision === 0 ? null : state.visible(current), reroute, current, previous);
            if (current.source === "recognition") {
                const remaining = current.observedAt + state.freshnessMs - Date.now();
                if (remaining > 0) expiry = setTimeout(() => install(current), remaining);
            }
            renderControls();
        }

        function accept(snapshot) {
            if (!state.valid(snapshot)) throw new Error("車位快照格式不正確。");
            if (snapshot.revision > current.revision) install(snapshot);
        }

        if (api) {
            startAzure();
        } else {
            const saved = localSnapshot();
            if (saved.revision) install(saved);
            window.addEventListener("storage", (event) => {
                if (event.key !== storageKey && event.key !== null) return;
                install(localSnapshot());
            });
        }

        function localSnapshot() {
            try {
                const saved = JSON.parse(localStorage.getItem(storageKey));
                return state.valid(saved) && saved.source === "demo" ? saved : state.blank;
            } catch {
                return state.blank;
            }
        }

        function writeLocal(snapshot) {
            try {
                if (snapshot.revision) localStorage.setItem(storageKey, JSON.stringify(snapshot));
                else localStorage.removeItem(storageKey);
            } catch {
                // Browsers can block local storage for file URLs. The current tab can still replay.
            }
            install(snapshot);
        }

        async function request(path, options = {}) {
            const response = await fetch(new URL(path, api), {
                cache: "no-store",
                signal: AbortSignal.timeout(8_000),
                ...options,
            });
            const result = await response.json().catch(() => null);
            if (!response.ok || !result) {
                const error = response.status === 401 || response.status === 403
                    ? "請輸入有效的 Azure 操作金鑰。"
                    : result?.error || "Azure 暫時無法同步車位。";
                throw new Error(error);
            }
            return result;
        }

        function startAzure() {
            let socket;
            let failures = 0;

            async function refresh() {
                try {
                    accept(await request("state"));
                    connection = socket?.readyState === WebSocket.OPEN ? "push" : "poll";
                } catch {
                    connection = "offline";
                }
                renderControls();
            }

            function reconnect() {
                const delay = Math.min(pollingMs, 1000 * (2 ** Math.min(failures++, 4)));
                setTimeout(connect, delay);
            }

            async function connect() {
                try {
                    const { url } = await request("negotiate");
                    if (typeof url !== "string" || !url.startsWith("wss://")) throw new Error("連線網址無效。");
                    socket = new WebSocket(url);
                    socket.addEventListener("open", () => {
                        failures = 0;
                        refresh();
                    });
                    socket.addEventListener("message", (event) => {
                        try {
                            const { revision } = JSON.parse(event.data);
                            if (Number.isSafeInteger(revision) && revision > current.revision) refresh();
                        } catch {
                            // Only parking update notifications trigger a refresh.
                        }
                    });
                    socket.addEventListener("close", () => {
                        refresh();
                        reconnect();
                    });
                } catch {
                    reconnect();
                }
            }

            install(state.blank, false);
            refresh();
            connect();
            setInterval(refresh, pollingMs);
        }

        async function publish(change, secret) {
            if (api) {
                const snapshot = await request("update", {
                    method: "POST",
                    headers: { "Content-Type": "application/json", "x-functions-key": secret },
                    body: JSON.stringify(change),
                });
                accept(snapshot);
                return snapshot;
            }
            const saved = localSnapshot();
            const snapshot = state.update(saved.revision > current.revision ? saved : current, change);
            writeLocal(snapshot);
            return snapshot;
        }

        async function playDemo() {
            busy = true;
            message = "";
            renderControls();
            try {
                const secret = key.value.trim();
                if (api && !secret) throw new Error("請先輸入 Azure 操作金鑰。");
                const choice = demoChoice();
                if (!choice.slotId) throw new Error("請選擇要模擬占用的空位。");
                const start = await publish({ action: "demo-reset", ...choice }, secret);
                await new Promise((resolve) => setTimeout(resolve, demoHoldMs));
                if (current.revision !== start.revision || current.demoTarget !== choice.slotId) {
                    throw new Error("展示快照已更新，請重新播放。");
                }
                await publish({ action: "demo-occupy", slotId: choice.slotId, expectedRevision: start.revision }, secret);
                showKey = false;
            } catch (error) {
                showKey = Boolean(api);
                message = error.message;
            } finally {
                busy = false;
                renderControls();
                if (showKey) key.focus();
            }
        }

        play.addEventListener("click", playDemo);
        targetSelect.addEventListener("change", () => {
            message = "";
            renderControls();
        });
        exit.addEventListener("click", () => {
            message = "";
            writeLocal(state.blank);
        });
        key.addEventListener("input", () => {
            message = "";
            renderControls();
        });
        renderControls();
        return { renderControls };
    };
})();
