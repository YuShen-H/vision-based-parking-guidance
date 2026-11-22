"""Small U-Net and geometry utilities for parking-slot semantic segmentation."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn


def read_bgr(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or '.png', image)
    if not ok:
        raise RuntimeError(f'Failed to encode {path}')
    encoded.tofile(str(path))


def letterbox(image, height, width, *, mask=False):
    """Fit while retaining aspect; returns padded image and (top,left,new_h,new_w)."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    top, left = (height - new_h) // 2, (width - new_w) // 2
    if image.ndim == 2:
        canvas = np.zeros((height, width), dtype=image.dtype)
    else:
        canvas = np.zeros((height, width, image.shape[2]), dtype=image.dtype)
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas, (top, left, new_h, new_w)


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, base=24):
        super().__init__()
        b = base
        self.enc1 = DoubleConv(3, b)
        self.enc2 = DoubleConv(b, b * 2)
        self.enc3 = DoubleConv(b * 2, b * 4)
        self.enc4 = DoubleConv(b * 4, b * 8)
        self.mid = DoubleConv(b * 8, b * 16)
        self.pool = nn.MaxPool2d(2)
        self.dec4 = DoubleConv(b * 16 + b * 8, b * 8)
        self.dec3 = DoubleConv(b * 8 + b * 4, b * 4)
        self.dec2 = DoubleConv(b * 4 + b * 2, b * 2)
        self.dec1 = DoubleConv(b * 2 + b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        from torch.nn import functional as F
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        z = self.mid(self.pool(s4))
        def up(y, skip, block):
            y = F.interpolate(y, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            return block(torch.cat([skip, y], dim=1))
        z = up(z, s4, self.dec4)
        z = up(z, s3, self.dec3)
        z = up(z, s2, self.dec2)
        z = up(z, s1, self.dec1)
        return self.out(z)


def image_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())
