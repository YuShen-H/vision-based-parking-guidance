"use strict";

globalThis.parkingCurvePath = function parkingCurvePath(points) {
    // The measured west-to-north transition makes a small upward jog.
    // Omit the two survey waypoints from the display curve only.
    const displayPoints = points.filter(([x, y]) => !(x >= 220 && x <= 246 && y >= 270 && y < 280));
    const corners = displayPoints.filter((point, i, line) => {
        if (i === 0 || i === line.length - 1) return true;
        const previous = line[i - 1];
        const next = line[i + 1];
        const dx = next[0] - previous[0];
        const dy = next[1] - previous[1];
        const length = Math.hypot(dx, dy);
        if (!length) return true;
        const along = ((point[0] - previous[0]) * dx + (point[1] - previous[1]) * dy) / (length * length);
        const offset = Math.abs((point[0] - previous[0]) * dy - (point[1] - previous[1]) * dx) / length;
        return !(along > 0 && along < 1 && offset < .6);
    });

    const pair = (point) => point.map((value) => Math.round(value * 100) / 100).join(",");
    const inset = (point, neighbor, distance, length) => point.map((value, axis) => (
        value + (neighbor[axis] - value) * (distance / length)
    ));

    let path = "M" + pair(corners[0]);
    for (let i = 1; i < corners.length - 1; i++) {
        const [before, corner, after] = corners.slice(i - 1, i + 2);
        const incoming = Math.hypot(corner[0] - before[0], corner[1] - before[1]);
        const outgoing = Math.hypot(corner[0] - after[0], corner[1] - after[1]);
        const radius = corner[0] < 280 && corner[1] < 400 ? 48 : 22;
        const setback = Math.min(radius, incoming * .42, outgoing * .42);
        if (setback === 0) continue;
        path += "L" + pair(inset(corner, before, setback, incoming))
            + "Q" + pair(corner) + " " + pair(inset(corner, after, setback, outgoing));
    }
    return path + "L" + pair(corners.at(-1));
};

globalThis.drawPolishedParkingRoute = function drawPolishedParkingRoute(layer, route, site, svg) {
    const d = globalThis.parkingCurvePath(route.points);
    const mask = svg("mask", {
        id: "route-reveal", maskUnits: "userSpaceOnUse", x: 0, y: 0, width: site.width, height: site.height,
    });
    mask.append(svg("path", { d, pathLength: 1, class: "route-reveal-stroke" }));
    const paths = svg("g", { mask: "url(#route-reveal)" });
    for (const kind of ["route-shadow", "route-line", "route-flow"]) paths.append(svg("path", { d, class: kind }));
    layer.append(mask, paths);
};
