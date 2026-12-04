"use strict";

const { app } = require("@azure/functions");
const { BlobServiceClient } = require("@azure/storage-blob");
const { WebPubSubServiceClient } = require("@azure/web-pubsub");
const { readFile } = require("node:fs/promises");
const { join } = require("node:path");
const { buffer } = require("node:stream/consumers");
const { create } = require("../live-state.js");
require("../site-data.js");
require("../snapshot.js");

const site = globalThis.parkingSite;
const parking = create(site);
const root = join(__dirname, "..");
const hubName = "ncu-parking";
const maxBytes = 2_000_000;
const files = {
    "index.html": "text/html; charset=utf-8",
    "v1.html": "text/html; charset=utf-8",
    "v2.html": "text/html; charset=utf-8",
    "v3.html": "text/html; charset=utf-8",
    "assets/bev.png": "image/png",
    "assets/detections.png": "image/png",
};
for (const name of ["v2.css", "v3.css", "v3-1.css", "styles.css"]) files[name] = "text/css; charset=utf-8";
for (const name of [
    "app.js", "site-data.js", "layout.js", "routing.js", "snapshot.js", "schematic.js",
    "recommendation.js", "route-visual.js", "live-state.js", "live-parking.js",
]) files[name] = "text/javascript; charset=utf-8";

let storage;
let pubSub;

function container() {
    const connection = process.env.PARKING_STORAGE_CONNECTION || process.env.AzureWebJobsStorage;
    if (!connection) throw new Error("Parking storage is not configured.");
    storage ??= BlobServiceClient.fromConnectionString(connection).getContainerClient("parking-guidance");
    return storage;
}

function hub() {
    const connection = process.env.PARKING_WEB_PUBSUB_CONNECTION;
    if (!connection) throw new Error("Parking Web PubSub is not configured.");
    pubSub ??= new WebPubSubServiceClient(connection, hubName);
    return pubSub;
}

function json(jsonBody, status = 200) {
    return { status, headers: { "Cache-Control": "no-store" }, jsonBody };
}

async function readSnapshot(blob) {
    try {
        const response = await blob.download();
        const snapshot = JSON.parse((await buffer(response.readableStreamBody)).toString("utf8"));
        if (!parking.valid(snapshot) || !response.etag) throw new Error("Stored parking state is invalid.");
        return { snapshot, etag: response.etag };
    } catch (error) {
        if (error.statusCode === 404) return { snapshot: parking.blank };
        throw error;
    }
}

async function save(change) {
    const directory = container();
    await directory.createIfNotExists();
    const blob = directory.getBlockBlobClient("ncu-v3-1.json");
    for (let attempt = 0; attempt < 5; attempt++) {
        const { snapshot, etag } = await readSnapshot(blob);
        const updated = parking.update(snapshot, change);
        try {
            await blob.uploadData(Buffer.from(JSON.stringify(updated)), {
                conditions: etag ? { ifMatch: etag } : { ifNoneMatch: "*" },
                blobHTTPHeaders: { blobContentType: "application/json" },
            });
            return updated;
        } catch (error) {
            if (error.statusCode !== 412 && error.code !== "BlobAlreadyExists") throw error;
        }
    }
    throw Object.assign(new Error("車位正在同步，請稍後重試。"), { status: 409 });
}

async function handleState(_request, context) {
    try {
        const { snapshot } = await readSnapshot(container().getBlockBlobClient("ncu-v3-1.json"));
        return json(snapshot);
    } catch (error) {
        context.error("Parking state read failed", error.code || error.name);
        return json({ error: "目前無法取得 Azure 車位狀態。" }, 503);
    }
}

async function handleNegotiate(_request, context) {
    try {
        const { url } = await hub().getClientAccessToken({ expirationTimeInMinutes: 10 });
        return json({ url });
    } catch (error) {
        context.error("Parking Web PubSub negotiation failed", error.code || error.name);
        return json({ error: "目前無法建立即時同步連線。" }, 503);
    }
}

async function handleUpdate(request, context) {
    if (Number(request.headers.get("content-length")) > maxBytes) return json({ error: "更新檔須小於 2 MB。" }, 413);
    let change;
    try {
        const body = await request.arrayBuffer();
        if (body.byteLength > maxBytes) return json({ error: "更新檔須小於 2 MB。" }, 413);
        change = JSON.parse(Buffer.from(body).toString("utf8").replace(/^\uFEFF/, ""));
    } catch {
        return json({ error: "請提供有效的 JSON。" }, 400);
    }

    if (change?.action === "recognition") {
        try {
            const states = globalThis.readParkingSnapshot(change.predictions, site);
            change = { action: "recognition", observedAt: change.observedAt, states };
        } catch (error) {
            return json({ error: error.message }, 400);
        }
    }

    try {
        const snapshot = await save(change);
        try {
            await hub().sendToAll({ revision: snapshot.revision });
        } catch (error) {
            context.warn("Parking update saved and available by polling", error.code || error.name);
        }
        return json(snapshot);
    } catch (error) {
        if (error.status === 400 || error.status === 409) return json({ error: error.message }, error.status);
        context.error("Parking state write failed", error.code || error.name);
        return json({ error: "目前無法發布 Azure 車位更新。" }, 503);
    }
}

async function handleDemo(request, context) {
    const file = request.params.file;
    if (!file) {
        return { status: 302, headers: { Location: "/api/demo/index.html" } };
    }
    if (!Object.hasOwn(files, file)) return { status: 404 };
    try {
        return {
            body: await readFile(join(root, file)),
            headers: {
                "Content-Type": files[file],
                "Cache-Control": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        };
    } catch (error) {
        context.error("Parking demo asset unavailable", error.code || error.name);
        return { status: 404 };
    }
}

app.http("parkingState", { route: "parking/state", methods: ["GET"], authLevel: "anonymous", handler: handleState });
app.http("parkingNegotiate", {
    route: "parking/negotiate", methods: ["GET"], authLevel: "anonymous", handler: handleNegotiate,
});
app.http("publishParkingState", {
    route: "parking/update", methods: ["POST"], authLevel: "function", handler: handleUpdate,
});
app.http("parkingDemo", { route: "demo/{*file}", methods: ["GET"], authLevel: "anonymous", handler: handleDemo });
