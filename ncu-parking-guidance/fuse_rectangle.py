"""Export a rectangular RGB BEV for the NCU front/rear 04 capture."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
SIZE = (1826, 1164)
CROP = (19, 22, 1797, 1147)  # Left, top, right (exclusive), bottom (exclusive) in the 04 BEV.
BACKGROUND_BGR = (39, 35, 32)

# Calibration for demo-video2/source/front.png and rear.png at their native sizes.
# Rear was registered to 04 with SIFT inliers. Front was registered to the 04
# north row, then adjusted with pavement landmarks for use along the lower edge.
FRONT_TO_BEV = np.array([
    [-6.1403533034, 2.5723949406, 7089.1363664532],
    [-0.0038621740, -7.3435905940, 6918.2952168431],
    [-0.0004057951, 0.0036234607, 2.7419280432],
])
REAR_TO_BEV = np.array([
    [2.3966954202, 2.1970313996, -1181.0076141359],
    [-0.0453259729, 5.1560661697, -1636.3163609601],
    [-0.0000361742, 0.0019123529, 1.0],
])


def read_photo(path, size):
    color = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if color is None or color.shape[1::-1] != size:
        raise ValueError(f'Expected a {size[0]} × {size[1]} image at {path}')
    return color


def project(image, homography):
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    return cv2.warpPerspective(image, homography, SIZE), cv2.warpPerspective(mask, homography, SIZE) == 255


def project_east_edge(front, x, y):
    # Align the front donor near the three east bay paint boundaries. Sample the
    # original image directly so the donor can extend beyond the 04 canvas.
    bev_rows = [0, 490, 590, 698, 935, 1163]
    front_rows = np.interp(y, bev_rows, [0, 625, 760, 890, 1020, 1163])
    front_cols = x + np.interp(y, bev_rows, [0, -13, -5, 0, 5, 0])
    front_coords = np.stack((front_cols, front_rows), axis=-1).astype(np.float32)
    mapping = cv2.perspectiveTransform(front_coords.reshape(1, -1, 2), np.linalg.inv(FRONT_TO_BEV))
    mapping = mapping.reshape(*x.shape, 2)
    mask = np.full(front.shape[:2], 255, dtype=np.uint8)
    valid = cv2.remap(mask, mapping, None, cv2.INTER_LINEAR) == 255
    return cv2.remap(front, mapping, None, cv2.INTER_LINEAR), valid & (x > 1585) & (y > 525)


def feather(preferred, preferred_valid, alternate, alternate_valid, margin, width, protect=None):
    distance = cv2.distanceTransform(preferred_valid.astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.clip((distance - margin) / width, 0, 1)
    weight[preferred_valid & ~alternate_valid] = 1
    if protect is not None:
        weight[preferred_valid & protect] = 1
    weight = weight[..., None]
    return np.rint(preferred * weight + alternate * (1 - weight)).astype(np.uint8)


def fuse(base, front, rear):
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    rear_rgb, rear_valid = project(rear, REAR_TO_BEV)
    front_rgb, front_valid = project(front, FRONT_TO_BEV)
    east_rgb, east_valid = project_east_edge(front, x, y)
    front_rgb[east_valid] = east_rgb[east_valid]
    front_valid |= east_valid

    supplemental = feather(rear_rgb, rear_valid, front_rgb, front_valid, margin=0, width=9)
    supplemental_valid = rear_valid | front_valid
    # The export uses a flat matte. The same RGB value also occurs naturally
    # inside vehicle shadows, so only the border-connected matte is invalid.
    matte = np.all(base == BACKGROUND_BGR, axis=2).astype(np.uint8)
    _, labels = cv2.connectedComponents(matte)
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    base_valid = ~np.isin(labels, np.unique(border[border != 0]))
    # Retain the 04 silhouettes and paint through the bays near the blend edges.
    protect_east_bays = (x >= 1588) & (y >= 425) & (y <= 707)
    protect_south_bays = (x >= 365) & (x <= 1530) & (y >= 900) & (y <= 1130)
    merged = feather(base, base_valid, supplemental, supplemental_valid,
                     margin=2, width=18, protect=protect_east_bays | protect_south_bays)

    left, top, right, bottom = CROP
    region = np.s_[top:bottom, left:right]
    covered = base_valid | supplemental_valid
    if not covered[region].all():
        raise ValueError('The rectangular export contains pixels outside the camera coverage')
    return merged[region]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--front', type=Path, required=True)
    parser.add_argument('--rear', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=HERE / 'ncu-bev-rectangle.png')
    args = parser.parse_args()
    base = read_photo(args.base, SIZE)
    front = read_photo(args.front, (1448, 1086))
    rear = read_photo(args.rear, (1498, 1050))
    image = fuse(base, front, rear)
    if args.output.suffix.lower() != '.png':
        parser.error('--output must end in .png')
    ok, png = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode the rectangular BEV')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    png.tofile(args.output)
    print(f'{args.output} ({image.shape[1]} × {image.shape[0]})')


if __name__ == '__main__':
    main()
