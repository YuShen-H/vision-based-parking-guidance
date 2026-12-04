"use strict";

globalThis.drawParkingSchematic = function drawParkingSchematic(layer, layout, svg, curvePath) {
    const paths = [
        { class: "site-outline", d: "M157 37H1540Q1586 37 1625 112L1770 326Q1790 357 1790 405V740Q1790 803 1752 855L1655 1089Q1638 1137 1590 1137H341Q294 1137 269 1094L78 792Q49 743 49 675V158Q49 37 157 37Z" },
        { class: "parking-island", d: "M251 75 1489 42Q1507 41 1512 62L1546 217Q1551 239 1529 242L270 251Q247 252 247 230V97Q247 81 251 75Z" },
        { class: "parking-island", d: "M278 363 351 295Q381 267 421 315L454 345 500 316Q520 299 552 320L600 362 641 327Q656 315 680 332L740 382 787 340Q806 328 826 352L877 392 928 350Q945 335 966 353L1012 391 1057 340Q1074 324 1097 349L1156 400 1206 352Q1221 337 1244 357L1399 508Q1418 527 1398 545L1194 738Q1177 753 1156 750L427 739Q396 739 378 718L278 560Q270 547 274 530L293 450 269 402Q261 383 278 363Z" },
        { class: "parking-island", d: "M350 887 1539 884Q1557 884 1557 905V1120Q1557 1139 1538 1139H347Q329 1139 329 1119L327 909Q327 891 350 887Z" },
        { class: "parking-island", d: "M1601 473 1776 462Q1791 461 1792 477L1800 697Q1801 714 1783 715L1607 724Q1590 724 1589 707L1579 491Q1579 475 1601 473Z" },
    ];

    for (const attributes of paths) layer.append(svg("path", attributes));

    const road = layout.edges.filter(({ kind }) => kind === "road" || kind === "entrance");
    const points = [layout.nodes[road[0].from], ...road.map(({ to }) => layout.nodes[to])];
    const tag = curvePath ? "path" : "polyline";
    const geometry = curvePath ? { d: curvePath(points) } : { points: points.map((point) => point.join(",")).join(" ") };
    layer.append(svg(tag, { ...geometry, class: "lane-edge" }), svg(tag, { ...geometry, class: "lane-surface" }));

    const restricted = svg("g", { class: "restricted-area" });
    restricted.append(svg("path", {
        d: "M1420 391 1500 391 1544 829 1453 829Z",
    }));
    for (const d of [
        "M1425 453l79-48", "M1430 525l79-48", "M1436 597l80-49",
        "M1441 669l81-50", "M1447 741l82-51", "M1453 813l83-52",
    ]) restricted.append(svg("path", { d, class: "restricted-stripe" }));
    layer.append(restricted);

    for (const [x, y, angle] of [[158, 462, -90], [655, 280, 0], [1190, 280, 0], [1572, 566, 85], [1057, 797, 180], [520, 797, 180]]) {
        layer.append(svg("path", {
            class: "lane-arrow",
            d: "M-19 0H16m-10-9 10 9-10 9",
            transform: "translate(" + x + "," + y + ") rotate(" + angle + ")",
        }));
    }
};

globalThis.createSchematicSlot = function createSchematicSlot(slot, svg, pulse) {
    const center = [0, 1].map((axis) => slot.quad.reduce((sum, point) => sum + point[axis], 0) / 4);
    const vertices = slot.quad.map((point) => point.map((value, axis) => (
        center[axis] + (value - center[axis]) * .9
    )));
    const inset = (a, b) => {
        const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
        return a.map((value, axis) => value + (b[axis] - value) * Math.min(.25, 12 / length));
    };
    const corners = vertices.map((vertex, index) => ({
        vertex,
        in: inset(vertex, vertices[(index + 3) % 4]),
        out: inset(vertex, vertices[(index + 1) % 4]),
    }));
    const shape = "M" + corners.map((corner) => (
        corner.in.join(",") + "Q" + corner.vertex.join(",") + " " + corner.out.join(",")
    )).join("L") + "Z";
    const outline = svg("g", { class: "schematic-slot", "data-slot-id": slot.id });
    const title = svg("title", {});
    const label = svg("text", { x: center[0], y: center[1], class: "slot-label" });
    label.textContent = slot.id;
    outline.append(title);
    if (pulse) outline.append(svg("path", { d: shape, class: "slot-pulse" }));
    outline.append(svg("path", { d: shape, class: "slot-tile" }), label);
    return { outline, title };
};
