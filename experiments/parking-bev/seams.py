import cv2
import numpy as np


def choose_seams(images, coverage, labels, band=85, scale=0.33):
    # Keep the search close to the resolution-based boundaries. Outside this
    # band, a pixel has only its original camera as a candidate.
    height, width = labels.shape
    size = (round(width * scale), round(height * scale))
    small_labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST_EXACT)
    radius = max(1, round(band * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    crops, corners, masks, active = [], [], [], []
    for index, (name, image) in enumerate(images.items()):
        owner = (small_labels == index).astype(np.uint8)
        visible = cv2.resize(coverage[name], size, interpolation=cv2.INTER_NEAREST_EXACT)
        support = cv2.bitwise_and(cv2.dilate(owner * 255, kernel), visible)
        x, y, w, h = cv2.boundingRect(support)
        if not w or not h:
            continue
        region = np.s_[y:y + h, x:x + w]
        small_image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        crops.append(np.ascontiguousarray(small_image[region], dtype=np.float32))
        corners.append((x, y))
        masks.append(cv2.UMat(support[region].copy()))
        active.append(index)

    if len(active) < 2:
        return labels.copy()

    finder = cv2.detail_GraphCutSeamFinder('COST_COLOR')
    solved = finder.find(crops, corners, masks)
    # Some OpenCV Python builds return masks, others update the UMat inputs.
    result = small_labels.copy()
    for index, mask, (x, y) in zip(active, masks if solved is None else solved, corners):
        mask = mask.get() if isinstance(mask, cv2.UMat) else mask
        h, w = mask.shape
        region = result[y:y + h, x:x + w]
        region[mask != 0] = index

    proposed = cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    result = labels.copy()
    for index, name in enumerate(images):
        select = (proposed == index) & (coverage[name] != 0) & (labels >= 0)
        result[select] = index
    return result


def seam_boundaries(labels):
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, :-1] |= ((labels[:, :-1] >= 0) & (labels[:, 1:] >= 0)
                         & (labels[:, :-1] != labels[:, 1:]))
    boundary[:-1, :] |= ((labels[:-1, :] >= 0) & (labels[1:, :] >= 0)
                         & (labels[:-1, :] != labels[1:, :]))
    return boundary


def overlay_seams(mosaic, labels):
    image = mosaic.copy()
    boundary = cv2.dilate(seam_boundaries(labels).astype(np.uint8), np.ones((2, 2), np.uint8))
    image[boundary != 0] = (65, 189, 255)
    return image


def measure_seams(labels, images, coverage):
    colors = np.stack(list(images.values())).astype(np.int16)
    valid = np.stack([coverage[name] != 0 for name in images])
    differences = []
    links = 0
    for dy, dx in ((0, 1), (1, 0)):
        first = labels[:labels.shape[0] - dy, :labels.shape[1] - dx]
        second = labels[dy:, dx:]
        y, x = np.where((first != second) & (first >= 0) & (second >= 0))
        a, b = first[y, x], second[y, x]
        links += len(y)
        overlap = valid[a, y, x] & valid[b, y, x]
        y, x, a, b = y[overlap], x[overlap], a[overlap], b[overlap]
        differences.extend(np.abs(colors[a, y, x] - colors[b, y, x]).mean(axis=1))
    values = np.asarray(differences)
    return {'boundary_edges': links, 'comparable_edges': len(values),
            'edges_over_25_rgb': int(np.count_nonzero(values > 25)),
            'mean_rgb_difference': round(float(values.mean()), 2) if len(values) else None}
