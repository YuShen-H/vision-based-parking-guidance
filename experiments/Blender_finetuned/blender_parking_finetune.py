"""Fine-tune the project's MultiTaskUNet on Blender renders and predict from RGB images."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


PROJECT = Path(r"C:\abc\ncu\CV\Project")
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))
from multitask_common import MultiTaskUNet, center_loss, make_targets, polygon_iou, transform_quads
from unet_common import letterbox, read_bgr, save_image

LABELS = ("empty", "occupied")
CORNER_UNIT = 32.0
MATCH_IOU = 0.5
NMS_IOU = 0.35
HEAT_THRESHOLDS = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
OCCUPANCY_THRESHOLDS = (0.4, 0.45, 0.5, 0.55, 0.6)


@dataclass
class Frame:
    path: Path
    scene: str
    camera: str
    size: tuple[int, int]
    quads: np.ndarray
    occupied: np.ndarray


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_scene(label_path, root):
    payload = read_json(label_path)
    scene = label_path.parent.relative_to(root).as_posix()
    if "cameras" in payload:
        cameras = payload["cameras"]
        size = tuple(payload["resolution"])
    else:
        cameras = payload
        meta = read_json(label_path.with_name("scene_metadata.json"))
        size = (meta["image_width"], meta["image_height"])

    frames = []
    for camera, rows in cameras.items():
        quads, occupancy, names = [], [], set()
        for row in rows:
            names.add(row.get("image", row.get("image_name")))
            if "frame_status" in row:
                if row["frame_status"] != "inside_frame":
                    continue
                polygon = row["polygon_pixel_unclipped"]
                polygon = json.loads(polygon) if isinstance(polygon, str) else polygon
            else:
                if not int(row["visible_all"]):
                    continue
                polygon = [[row[f"p{i}_x"], row[f"p{i}_y"]] for i in range(1, 5)]
            quad = np.asarray(polygon, dtype=np.float32)
            width, height = size
            if (quad.shape != (4, 2) or not np.isfinite(quad).all() or
                    np.any(quad < 0) or np.any(quad >= [width, height]) or
                    cv2.contourArea(quad) <= 10):
                raise ValueError(f"Invalid full-slot polygon in {scene}/{camera}: {row['slot_id']}")
            occupied = int(row["occupied"])
            if occupied not in (0, 1):
                raise ValueError(f"Invalid occupancy in {scene}/{camera}")
            quads.append(quad)
            occupancy.append(occupied)
        if len(names) != 1 or None in names:
            raise ValueError(f"Expected one image in {scene}/{camera}")
        path = label_path.with_name(names.pop())
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(Frame(path, scene, camera, size, np.asarray(quads, np.float32).reshape(-1, 4, 2),
                            np.asarray(occupancy, np.int64)))
    return frames


def split_dataset(root, seed):
    groups = defaultdict(list)
    splits = {name: [] for name in ("train", "val", "test", "extra")}
    for label in sorted(root.glob("*/output/**/parking_slot_camera_rois.json")):
        if not next(label.parent.glob("Parking_Cam_*.png"), None):
            continue
        rel = label.relative_to(root).parts
        frames = read_scene(label, root)
        if label.parent.name.startswith("scene_"):
            groups[(rel[0], label.parent.parent.name)].append(frames)
        else:
            splits["extra"].extend(frames)
    rng = random.Random(seed)
    for key, scenes in groups.items():
        if len(scenes) < 3:
            raise ValueError(f"Need at least three scenes in {key} for a grouped split")
        rng.shuffle(scenes)
        held_out = max(1, round(len(scenes) * 0.1))
        for index, frames in enumerate(scenes):
            split = "test" if index < held_out else "val" if index < 2 * held_out else "train"
            splits[split].extend(frames)
    if any(not splits[name] for name in ("train", "val", "test")):
        raise ValueError(f"No usable grouped dataset at {root}")
    return splits


def load_image(path, height, width, expected_size=None):
    image = read_bgr(path)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    size = (image.shape[1], image.shape[0])
    if expected_size is not None and size != expected_size:
        raise ValueError(f"Image size {size} differs from {expected_size}: {path}")
    boxed, padding = letterbox(image, height, width)
    return cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB), size, padding


def cache_images(records, shape):
    def prepare(frame):
        return load_image(frame.path, *shape, frame.size)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(prepare, records))


class TrainingFrames(Dataset):
    def __init__(self, records, shape):
        self.images = cache_images(records, shape)
        self.records = records
        self.targets = []
        height, width = shape
        max_slots = max(len(frame.quads) for frame in records)
        cache = {}
        for frame in records:
            variants = []
            for flip in (False, True):
                key = (frame.size, frame.quads.tobytes(), flip)
                if key not in cache:
                    original_shape = frame.size[::-1]
                    quads = transform_quads(frame.quads, original_shape, height, width, flip)
                    heat, seg, centers, _ = make_targets(quads, height, width, sigma=2.25)
                    count = len(quads)
                    if len(centers) != count:
                        raise ValueError(f"Slot centers collide at the training resolution: {frame.path}")
                    xy = np.zeros((max_slots, 2), np.int64)
                    xy[:count] = centers
                    corners = np.zeros((max_slots, 4, 2), np.float32)
                    corners[:count] = quads
                    cache[key] = (heat[None].astype(np.float16), seg, xy, corners)
                variants.append(cache[key])
            self.targets.append(variants)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image = self.images[index][0]
        flip = random.random() < 0.5
        if flip:
            image = image[:, ::-1].copy()
        heat, seg, centers, corners = self.targets[index][int(flip)]
        state = np.full(len(centers), -1, np.int64)
        occupied = self.records[index].occupied
        state[:len(occupied)] = occupied
        return image, heat, seg, centers, corners, state


class BlenderUNet(MultiTaskUNet):
    def __init__(self, base):
        super().__init__(base)
        self.occupancy_head = nn.Sequential(
            nn.Conv2d(base, base, 3, dilation=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 1, 1),
        )

    def forward(self, image):
        s1 = self.enc1(image)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        features = self.mid(self.pool(s4))
        for skip, block in ((s4, self.dec4), (s3, self.dec3), (s2, self.dec2), (s1, self.dec1)):
            upsized = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            features = block(torch.cat((skip, upsized), dim=1))
        return self.out(features), self.center_head(features), self.corner_head(features), self.occupancy_head(features)


def initialize_model(checkpoint):
    if checkpoint.get("model") != "multitask_unet":
        raise ValueError("Expected the original MultiTaskUNet checkpoint")
    model = BlenderUNet(checkpoint["base"])
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    if set(missing) != {f"occupancy_head.{name}" for name in model.occupancy_head.state_dict()} or unexpected:
        raise ValueError(f"Incompatible pretrained weights: missing={missing}, unexpected={unexpected}")
    # The pretrained offsets are fractions of the original input width and height.
    # Predict in fixed pixel units so thin and large slots share the same output scale.
    scale = torch.tensor([checkpoint["width"], checkpoint["height"]]).repeat(4) / CORNER_UNIT
    with torch.no_grad():
        model.corner_head[-1].weight.mul_(scale[:, None, None, None])
        model.corner_head[-1].bias.mul_(scale)
    return model


def normalize(images, augment=False):
    images = images.float().div_(255)
    if augment:
        shape = (len(images), 1, 1, 1)
        contrast = images.new_empty(shape).uniform_(0.82, 1.18)
        brightness = images.new_empty(shape).uniform_(-0.055, 0.055)
        images = (images * contrast + brightness).clamp_(0, 1)
    mean = images.new_tensor([0.485, 0.456, 0.406])
    std = images.new_tensor([0.229, 0.224, 0.225])
    return ((images - mean) / std).permute(0, 3, 1, 2)


def slot_losses(offsets, occupancy, xy, corners, states, shifts):
    _, _, height, width = offsets.shape
    samples = xy[:, :, None] + shifts
    x = samples[..., 0].clamp(0, width - 1)
    y = samples[..., 1].clamp(0, height - 1)
    batch = torch.arange(len(xy), device=xy.device)[:, None, None]
    active = states >= 0
    weight = active[:, :, None] * shifts.new_tensor([1, 0.4, 0.4, 0.4, 0.4], dtype=torch.float32)
    count = weight.sum().clamp_min(1)

    logits = occupancy[batch, 0, y, x].float()
    labels = states[:, :, None].clamp_min(0).expand_as(logits).float()
    occ_loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weight).sum() / count

    predicted = offsets.permute(0, 2, 3, 1)[batch, y, x].float().unflatten(-1, (4, 2)) * CORNER_UNIT
    predicted = predicted + torch.stack((x, y), dim=-1).unsqueeze(-2)
    span = (corners.amax(dim=-2) - corners.amin(dim=-2)).clamp_min(6)
    cyclic = torch.stack([corners.roll(i, dims=-2) for i in range(4)], dim=2)
    error = (predicted.unsqueeze(3) - cyclic.unsqueeze(2)).abs() / span[:, :, None, None, None]
    loss = torch.where(error < 0.15, error.square() / 0.30, error - 0.075)
    best_order = loss.mean(dim=(-1, -2)).amin(dim=-1)
    return (best_order * weight).sum() / count, occ_loss


def overlap_matrix(first, second):
    matrix = np.zeros((len(first), len(second)), np.float32)
    if len(first) and len(second):
        overlap = ((first.min(axis=1)[:, None] < second.max(axis=1)[None]) &
                   (second.min(axis=1)[None] < first.max(axis=1)[:, None])).all(axis=-1)
        for i, j in zip(*np.where(overlap)):
            matrix[i, j] = polygon_iou(first[i], second[j])
    return matrix


def decode_candidates(model, images, device):
    pixels = torch.from_numpy(np.stack([image[0] for image in images])).to(device)
    with torch.inference_mode(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        _, heatmap, offsets, occupancy = model(normalize(pixels))
        heat = heatmap.float().sigmoid()
        height, width = heat.shape[-2:]
        maxima = F.max_pool2d(heat, 9, stride=1, padding=4)
        scores, flat = torch.where(heat == maxima, heat, 0).flatten(1).topk(min(128, height * width))
        xy = torch.stack((flat % width, flat // width), dim=-1)
        corner_vectors = offsets.float().flatten(2).gather(2, flat[:, None].expand(-1, 8, -1))
        quads = xy.unsqueeze(2) + corner_vectors.transpose(1, 2).unflatten(-1, (4, 2)) * CORNER_UNIT
        probabilities = occupancy.float().flatten(1).gather(1, flat).sigmoid()
        scores, xy, quads, probabilities = (tensor.cpu().numpy() for tensor in (scores, xy, quads, probabilities))

    all_predictions = []
    for (_, (ow, oh), (top, left, new_h, new_w)), score, centers, corners, prob in zip(
            images, scores, xy, quads, probabilities):
        predictions = []
        for confidence, (x, y), quad, occupied in zip(score, centers, corners, prob):
            if confidence < min(HEAT_THRESHOLDS):
                break
            if not (left <= x < left + new_w and top <= y < top + new_h):
                continue
            quad = (quad - np.array([left, top], np.float32)) * np.array([ow / new_w, oh / new_h], np.float32)
            quad = np.clip(quad, 0, [ow - 1, oh - 1]).astype(np.float32)
            quad = cv2.convexHull(quad).reshape(-1, 2)
            if len(quad) == 4 and cv2.contourArea(quad) >= 30:
                predictions.append((quad, float(confidence), float(occupied)))
        polygons = np.asarray([prediction[0] for prediction in predictions], np.float32).reshape(-1, 4, 2)
        pairs = overlap_matrix(polygons, polygons)
        kept = []
        for index in range(len(predictions)):
            if not np.any(pairs[index, kept] > NMS_IOU):
                kept.append(index)
        all_predictions.append([predictions[index] for index in kept])
    return all_predictions


def predict_frames(model, images, device, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(images), batch_size):
        predictions.extend(decode_candidates(model, images[start:start + batch_size], device))
    return predictions


def count_matches(frame, predictions, heat_threshold, occupancy_thresholds, overlaps):
    count = sum(score >= heat_threshold for _, score, _ in predictions)
    overlaps = overlaps[:count]
    cost = np.where(overlaps >= MATCH_IOU, -(min(overlaps.shape) + 1) - overlaps, 0)
    rows, cols = linear_sum_assignment(cost)
    matched = overlaps[rows, cols] >= MATCH_IOU
    rows, cols = rows[matched], cols[matched]
    gt_counts = np.bincount(frame.occupied, minlength=2)
    probabilities = np.asarray([prediction[2] for prediction in predictions[:count]])
    scores = []
    for threshold in occupancy_thresholds:
        classes = (probabilities >= threshold).astype(np.int64)
        pred_counts = np.bincount(classes, minlength=2)
        confusion = np.bincount(2 * frame.occupied[cols] + classes[rows], minlength=4)
        scores.append(np.r_[gt_counts, pred_counts, confusion, overlaps[rows, cols].sum()])
    return np.asarray(scores)


def summarize(counts):
    gt = counts[:2].astype(int)
    pred = counts[2:4].astype(int)
    confusion = counts[4:8].reshape(2, 2).astype(int)
    matched = int(confusion.sum())
    correct = int(confusion.trace())
    gt_total, pred_total = int(gt.sum()), int(pred.sum())

    def f1(tp, total):
        return 2 * tp / max(1, total)

    class_f1 = {label: f1(int(confusion[i, i]), int(gt[i] + pred[i])) for i, label in enumerate(LABELS)}
    return {
        "gt_slots": gt_total,
        "predicted_slots": pred_total,
        "matched_slots": matched,
        "correctly_localized_and_classified": correct,
        "localization_precision": matched / max(1, pred_total),
        "localization_recall": matched / max(1, gt_total),
        "localization_f1": f1(matched, gt_total + pred_total),
        "matched_mean_iou": float(counts[8] / max(1, matched)),
        "matched_occupancy_accuracy": correct / max(1, matched),
        "joint_f1": f1(correct, gt_total + pred_total),
        "joint_macro_f1": sum(class_f1.values()) / len(LABELS),
        "joint_f1_by_class": class_f1,
        "gt_by_class": dict(zip(LABELS, map(int, gt))),
        "predicted_by_class": dict(zip(LABELS, map(int, pred))),
        "matched_confusion_true_rows_predicted_columns": confusion.tolist(),
    }


def select_thresholds(records, predictions):
    counts = np.zeros((len(HEAT_THRESHOLDS), len(OCCUPANCY_THRESHOLDS), 9))
    for frame, detections in zip(records, predictions):
        polygons = np.asarray([detection[0] for detection in detections], np.float32).reshape(-1, 4, 2)
        overlaps = overlap_matrix(polygons, frame.quads)
        for index, thresh in enumerate(HEAT_THRESHOLDS):
            counts[index] += count_matches(frame, detections, thresh, OCCUPANCY_THRESHOLDS, overlaps)
    options = [(summarize(counts[i, j]), heat, occupancy) for i, heat in enumerate(HEAT_THRESHOLDS)
               for j, occupancy in enumerate(OCCUPANCY_THRESHOLDS)]
    return max(options, key=lambda row: (row[0]["joint_macro_f1"], row[0]["matched_mean_iou"], -abs(row[2] - 0.5)))


def labeled_predictions(candidates, heat_threshold, occupancy_threshold):
    result = []
    for quad, score, probability in candidates:
        if score >= heat_threshold:
            result.append({"quad": quad.tolist(), "score": score, "occupied_probability": probability,
                           "occupancy": LABELS[int(probability >= occupancy_threshold)]})
    return result


def draw_predictions(image_path, predictions, out_path):
    image = read_bgr(image_path)
    for prediction in predictions:
        occupied = prediction["occupancy"] == "occupied"
        color = (58, 89, 255) if occupied else (98, 235, 75)
        points = np.rint(prediction["quad"]).astype(np.int32)
        cv2.polylines(image, [points], True, color, 2, cv2.LINE_AA)
        x, y = np.rint(points.mean(axis=0)).astype(int)
        label = "O" if occupied else "E"
        cv2.putText(image, label, (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (18, 19, 22), 3, cv2.LINE_AA)
        cv2.putText(image, label, (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    occupied = sum(prediction["occupancy"] == "occupied" for prediction in predictions)
    cv2.rectangle(image, (8, 8), (358, 47), (24, 26, 30), -1)
    cv2.putText(image, f"E  empty   {len(predictions) - occupied}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, (98, 235, 75), 1, cv2.LINE_AA)
    cv2.putText(image, f"O  occupied   {occupied}", (180, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, (58, 89, 255), 1, cv2.LINE_AA)
    save_image(out_path, image)


def evaluate_split(records, predictions, checkpoint, out, name):
    heat = checkpoint["heat_threshold"]
    occupancy = checkpoint["occupancy_threshold"]
    per_frame = []
    exported = []
    grouped = defaultdict(list)
    examples = {}
    for frame, detections in zip(records, predictions):
        polygons = np.asarray([detection[0] for detection in detections], np.float32).reshape(-1, 4, 2)
        counts = count_matches(frame, detections, heat, [occupancy], overlap_matrix(polygons, frame.quads))[0]
        layout = frame.scene.split("/")[0] if name == "test" else frame.scene
        grouped[layout].append(counts)
        per_frame.append({"image": str(frame.path), "scene": frame.scene, "camera": frame.camera, **summarize(counts)})
        labeled = labeled_predictions(detections, heat, occupancy)
        exported.append({"image": str(frame.path), "scene": frame.scene, "camera": frame.camera, "slots": labeled})
        example = (layout, frame.camera)
        if name == "test" and frame.camera in ("Front_Left", "Top"):
            if example not in examples or min(counts[:2]) > examples[example][0]:
                examples[example] = (min(counts[:2]), frame.path, labeled)
    for (layout, camera), (_, path, labeled) in examples.items():
        draw_predictions(path, labeled, out / "examples" / f"{layout}_{camera}.png")
    group_totals = {group: np.sum(values, axis=0) for group, values in grouped.items()}
    write_json(out / f"{name}_predictions.json", exported)
    return {"images": len(records), "scenes": len({frame.scene for frame in records}),
            **summarize(np.sum(list(group_totals.values()), axis=0)),
            "by_layout_or_scene": {group: summarize(values) for group, values in group_totals.items()},
            "by_image": per_frame}


def train(args, device):
    started = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", {**vars(args), "data": str(args.data), "pretrained": str(args.pretrained),
                                         "out": str(args.out), "device": str(device)})
    records = split_dataset(args.data, args.seed)
    splits = {}
    for split, frames in records.items():
        splits[split] = {"images": len(frames), "scenes": sorted({frame.scene for frame in frames}),
                         "slots": sum(len(frame.occupied) for frame in frames),
                         "occupied_slots": sum(int(frame.occupied.sum()) for frame in frames)}
        print(f"{split}: {len(frames)} images, {len(splits[split]['scenes'])} scenes, {splits[split]['slots']} slots")
    write_json(args.out / "split.json", splits)
    original = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    model = initialize_model(original).to(device=device, memory_format=torch.channels_last)
    shape = (args.height, args.width)
    print(f"Initialized from {args.pretrained} (epoch {original['epoch']}) on {device}; input {shape}")
    del original
    dataset = TrainingFrames(records["train"], shape)
    validation_images = cache_images(records["val"], shape)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.15)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    seg_weights = torch.tensor([0.4, 1.0, 2.0], device=device)
    shifts = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], device=device)
    history = []
    best_rank = (-1.0, -1.0)
    best_path = args.out / "best_multitask_unet_blender.pt"
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        totals = torch.zeros(4, device=device)
        for step, batch in enumerate(loader, 1):
            image, heat, mask, xy, corners, states = (part.to(device, non_blocking=True) for part in batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                seg, centers, offsets, occupancy = model(normalize(image, augment=True))
                h_loss = center_loss(centers, heat.float())
                c_loss, o_loss = slot_losses(offsets, occupancy, xy, corners, states, shifts)
                s_loss = F.cross_entropy(seg.float(), mask.long(), weight=seg_weights)
                loss = h_loss + 3.0 * c_loss + 1.4 * o_loss + 0.25 * s_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            totals += torch.stack((h_loss.detach(), c_loss.detach(), o_loss.detach(), s_loss.detach())) * len(image)
            if epoch == 1 and step % 30 == 0:
                print(f"Training step {step}/{len(loader)} | loss {loss.item():.4f} | {time.monotonic() - epoch_start:.1f}s")
        scheduler.step()
        components = (totals / len(dataset)).tolist()
        if not all(np.isfinite(components)):
            raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
        row = dict(zip(("center_loss", "corner_loss", "occupancy_loss", "segmentation_loss"), components))
        predictions = predict_frames(model, validation_images, device, args.batch_size)
        summary, heat, occupancy = select_thresholds(records["val"], predictions)
        row.update(epoch=epoch, heat_threshold=heat, occupancy_threshold=occupancy, **summary)
        history.append(row)
        write_json(args.out / "history.json", history)
        rank = (summary["joint_macro_f1"], summary["matched_mean_iou"])
        if rank > best_rank:
            best_rank = rank
            torch.save({"model": "blender_multitask_unet", "state_dict": model.state_dict(), "base": model.out.in_channels,
                        "height": args.height, "width": args.width, "epoch": epoch, "labels": list(LABELS),
                        "heat_threshold": heat, "occupancy_threshold": occupancy, "pretrained": str(args.pretrained),
                        "validation": summary}, best_path)
        print(f"Epoch {epoch:02d}/{args.epochs} | val localization F1 {summary['localization_f1']:.4f} | "
              f"val occupancy acc {summary['matched_occupancy_accuracy']:.4f} | val joint macro F1 {rank[0]:.4f} | "
              f"{time.monotonic() - epoch_start:.1f}s")

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    final = {"epoch": best["epoch"], "match_iou": MATCH_IOU, "heat_threshold": best["heat_threshold"],
             "occupancy_threshold": best["occupancy_threshold"], "validation": best["validation"]}
    for name in ("test", "extra"):
        if records[name]:
            images = cache_images(records[name], shape)
            predictions = predict_frames(model, images, device, args.batch_size)
            final[name] = evaluate_split(records[name], predictions, best, args.out, name)
            summary = final[name]
            print(f"{name}: localization F1 {summary['localization_f1']:.4f}, "
                  f"matched occupancy accuracy {summary['matched_occupancy_accuracy']:.4f}, "
                  f"joint macro F1 {summary['joint_macro_f1']:.4f}")
    final["elapsed_seconds"] = round(time.monotonic() - started, 1)
    write_json(args.out / "metrics.json", final)
    print(f"Saved {best_path} and metrics in {args.out}")


def predict(args, device):
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    if checkpoint.get("model") != "blender_multitask_unet":
        raise ValueError("Expected a checkpoint trained by this script")
    model = BlenderUNet(checkpoint["base"]).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["state_dict"])
    shape = (checkpoint["height"], checkpoint["width"])
    args.out.mkdir(parents=True, exist_ok=True)
    images = [load_image(path, *shape) for path in args.images]
    detections = predict_frames(model, images, device, batch_size=8)
    result = []
    for index, (path, candidates) in enumerate(zip(args.images, detections), 1):
        slots = labeled_predictions(candidates, checkpoint["heat_threshold"], checkpoint["occupancy_threshold"])
        result.append({"image": str(path.resolve()), "slots": slots})
        draw_predictions(path, slots, args.out / f"{index:03d}_{path.stem}.png")
        print(f"{path.name}: {len(slots)} slots, {sum(slot['occupancy'] == 'occupied' for slot in slots)} occupied")
    write_json(args.out / "predictions.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    trainer = modes.add_parser("train")
    trainer.add_argument("--data", type=Path, default=PROJECT / "blender_parking")
    trainer.add_argument("--pretrained", type=Path, default=PROJECT / "runs/multitask_unet/best_multitask_unet.pt")
    trainer.add_argument("--out", type=Path, required=True)
    trainer.add_argument("--epochs", type=int, default=16)
    trainer.add_argument("--batch-size", type=int, default=8)
    trainer.add_argument("--height", type=int, default=288)
    trainer.add_argument("--width", type=int, default=512)
    trainer.add_argument("--lr", type=float, default=2e-4)
    trainer.add_argument("--seed", type=int, default=42)
    predictor = modes.add_parser("predict")
    predictor.add_argument("--model", type=Path, required=True)
    predictor.add_argument("--images", type=Path, nargs="+", required=True)
    predictor.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train" and (min(args.height, args.width, args.batch_size, args.epochs) < 1 or
                                  args.height % 16 or args.width % 16 or args.lr <= 0):
        parser.error("Use positive training arguments and image dimensions divisible by 16")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "train":
        train(args, device)
    else:
        predict(args, device)


if __name__ == "__main__":
    main()
