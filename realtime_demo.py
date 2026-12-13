#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Қазақ дактилін нақты уақытта тану — дербес демо.

Файл ешқандай жергілікті модульді импорттамайды: барлық препроцессинг,
MediaPipe детекторы, белгілер және модельдер осы файлдың ішінде.

Іске қосу:
    python realtime_demo.py --backend vit --weights runs/vit/best.pt
    python realtime_demo.py --backend yolo --weights runs/yolo/best.pt
    python realtime_demo.py --backend mediapipe --weights runs/mediapipe/best.pt

Клавиатура: q — шығу, c — тазалау, Space — бос орын, Backspace — өшіру, s — кадр сақтау.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

# ============================== SHARED START ==============================
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
N_FEATURES = 75

LETTERS = {
    "A": "А", "AE": "Ә", "B": "Б", "C": "С", "CC": "Ц", "CH": "Ч", "D": "Д",
    "E": "Е", "EA": "Э", "F": "Ф", "G": "Г", "GG": "Ғ", "h": "Һ", "I": "И",
    "II": "Ы", "III": "І", "IO": "Ё", "IY": "Й", "J": "Ж", "JI": "Ъ", "JU": "Ь",
    "K": "К", "KK": "Қ", "L": "Л", "M": "М", "N": "Н", "NN": "Ң", "O": "О",
    "P": "П", "R": "Р", "SH": "Ш", "SHI": "Щ", "T": "Т", "U": "У", "UO": "Ө",
    "UU": "Ұ", "V": "В", "X": "Х", "Y": "Ү", "YA": "Я", "YU": "Ю", "Z": "З",
}


def letter_for(name) -> str:
    return LETTERS.get(str(name), LETTERS.get(str(name).upper(), str(name)))


def build_train_transform(size: int = IMG_SIZE):
    """Тек оқытуға: камера жағдайын имитациялайды, айна (flip) жоқ."""
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.70, 1.0), ratio=(0.88, 1.12), antialias=True),
        T.RandomApply([T.RandomAffine(degrees=10, translate=(0.05, 0.05),
                                      scale=(0.9, 1.1), shear=5, fill=0)], p=0.7),
        T.RandomPerspective(distortion_scale=0.10, p=0.25, fill=0),
        T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.03),
        T.RandomApply([T.GaussianBlur(3, (0.1, 1.3))], p=0.3),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.10), value="random"),
    ])


def build_eval_transform(size: int = IMG_SIZE):
    from torchvision import transforms as T

    return T.Compose([T.Resize((size, size), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])


def crop_square(frame, bbox, pad: float = 0.10):
    """bbox айналасындағы шаршы кроп (пропорция бұзылмауы үшін)."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    side = max(side, 16.0)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x1, y1 = int(cx + side / 2), int(cy + side / 2)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - w), max(0, y1 - h)
    if left or top or right or bottom:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
        x0, x1 = x0 + left, x1 + left
        y0, y1 = y0 + top, y1 + top
    crop = frame[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return crop if crop.size else frame


def landmarks_bbox(lm, width: int, height: int, pad: float = 0.35):
    xs, ys = lm[:, 0] * width, lm[:, 1] * height
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(max(x1 - x0, y1 - y0) * (1 + 2 * pad), 32.0)
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def _angle(a, b, c):
    ba, bc = a - b, c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    return float(np.arccos(np.clip(float(np.dot(ba, bc)) / denom, -1.0, 1.0)) / np.pi)


def landmarks_to_features(lm) -> np.ndarray:
    """21 landmark -> 75 белгі (аудару, масштабтау, бүгілу, қашықтық, ашылу)."""
    lm = np.asarray(lm, dtype=np.float32)
    xy, z = lm[:, :2], lm[:, 2]
    rel = xy - xy[0]
    scale = float(np.linalg.norm(rel[9]))
    if scale < 1e-4:
        scale = float(np.max(np.linalg.norm(rel, axis=1))) + 1e-4
    rel = rel / scale
    z = (z - z[0]) / scale

    fingers = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
               "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    curls = np.array([_angle(rel[mcp], rel[pip], rel[tip]) for mcp, pip, _d, tip in fingers.values()], np.float32)
    tips = (8, 12, 16, 20)
    dists = np.array([np.linalg.norm(rel[t] - rel[4]) for t in tips], np.float32)
    v = {k: (rel[t] - rel[0]) / (np.linalg.norm(rel[t] - rel[0]) + 1e-8) for k, (_m, _p, _d, t) in fingers.items()}
    spread = np.array([
        _angle(v["index"], np.zeros(2, np.float32), v["middle"]),
        _angle(v["middle"], np.zeros(2, np.float32), v["ring"]),
        _angle(v["ring"], np.zeros(2, np.float32), v["pinky"]),
    ], np.float32)
    return np.concatenate([rel.reshape(-1), z, curls, dists, spread]).astype(np.float32)


class LandmarkMLP(nn.Module):
    def __init__(self, in_dim: int = N_FEATURES, n_classes: int = 42, hidden=(256, 128), p: float = 0.25):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_scale", torch.ones(in_dim))

    def set_norm(self, mean, scale):
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_scale.copy_(torch.as_tensor(scale, dtype=torch.float32).clamp_min(0.02))

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_scale)


def build_vit(backbone: str, n_classes: int, pretrained: bool = True, img_size: int = IMG_SIZE):
    import timm

    return timm.create_model(backbone, pretrained=pretrained, num_classes=n_classes,
                             img_size=img_size, drop_rate=0.1, drop_path_rate=0.1)


HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_PATH = Path("models/hand_landmarker.task")


def ensure_hand_model(path=None) -> Path:
    target = Path(path or os.environ.get("DACTYL_HAND_MODEL") or HAND_MODEL_PATH)
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    print(f"MediaPipe моделі жүктелуде -> {target}")
    urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
    tmp.replace(target)
    return target


class HandDetector:
    """MediaPipe: ескі Solutions (0.10.x) немесе жаңа Tasks (1.x)."""

    def __init__(self, static: bool = True, max_hands: int = 1, min_conf: float = 0.3, fps: float = 30.0):
        import mediapipe as mp

        self.mp, self.static, self.fps, self.ts = mp, static, fps, 0
        self.hands = self.landmarker = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.backend = "solutions"
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=static, max_num_hands=max_hands, model_complexity=1,
                min_detection_confidence=min_conf, min_tracking_confidence=0.5)
            return

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.backend = "tasks"
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.IMAGE if static else vision.RunningMode.VIDEO,
            num_hands=max_hands, min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb):
        rgb = np.ascontiguousarray(rgb)
        if self.hands is not None:
            res = self.hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None
            return np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark], np.float32)

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        if self.static:
            res = self.landmarker.detect(image)
        else:
            self.ts += int(1000 / max(1.0, self.fps))
            res = self.landmarker.detect_for_video(image, self.ts)
        if not res.hand_landmarks:
            return None
        return np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)

    def close(self):
        for obj in (self.hands, self.landmarker):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self.hands = self.landmarker = None


def top_k(probs, k: int = 3):
    p = np.asarray(probs, np.float32).ravel()
    idx = np.argsort(-p)[:k]
    return [(int(i), float(p[i])) for i in idx]


class Smoother:
    """Ықтималдықтардың жылжымалы орташасы + тұрақтылық талабы."""

    def __init__(self, window: int = 9, min_votes: int = 5):
        from collections import deque

        self.buf = deque(maxlen=int(window))
        self.min_votes = int(min_votes)

    def reset(self):
        self.buf.clear()

    def update(self, probs):
        p = np.asarray(probs, np.float32).ravel()
        self.buf.append(p)
        avg = np.mean(np.stack(list(self.buf)), axis=0)
        idx, conf = int(avg.argmax()), float(avg.max())
        votes = sum(int(np.argmax(q)) == idx for q in self.buf)
        return idx, conf, votes >= min(self.min_votes, len(self.buf))


def put_text(img, lines):
    """Кириллицаны PIL арқылы салады (cv2.putText қазақ әрпін білмейді)."""
    from PIL import Image, ImageDraw, ImageFont

    fonts = [Path("C:/Windows/Fonts/DejaVuSans.ttf"), Path("C:/Windows/Fonts/arial.ttf"),
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]

    def font(size):
        for path in fonts:
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), int(size))
                except Exception:
                    pass
        return ImageFont.load_default()

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, org, size, color, stroke in lines:
        draw.text((int(org[0]), int(org[1])), str(text), font=font(size),
                  fill=tuple(int(c) for c in color), stroke_width=int(stroke), stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
# =============================== SHARED END ===============================


class CropBackend:
    """Кропты классификациялайтын модельдер (YOLO, ViT)."""

    is_crop = True

    def __init__(self, weights, device, img_size=IMG_SIZE, **kw):
        self.device, self.img_size = device, int(img_size)
        self.transform = build_eval_transform(self.img_size)
        self.classes = []
        self.model = None

    def _tensor(self, crop):
        from PIL import Image

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def probs(self, crop, landmarks=None):
        if crop is None or crop.size == 0:
            return None
        x = self._tensor(crop)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            logits = self.model(x)
        return torch.softmax(logits.float(), 1)[0].cpu().numpy()


class VitBackend(CropBackend):
    def __init__(self, weights, device, **kw):
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        super().__init__(weights, device, img_size=ckpt.get("img_size", IMG_SIZE))
        self.classes = ckpt["classes"]
        self.model = build_vit(ckpt.get("backbone", "vit_small_patch16_224.augreg_in1k"),
                               len(self.classes), pretrained=False, img_size=self.img_size)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()


class YoloBackend(CropBackend):
    def __init__(self, weights, device, **kw):
        from ultralytics import YOLO

        self.device = "cpu" if device == "cpu" else 0
        self.img_size = IMG_SIZE
        self.model = YOLO(str(weights))
        names = self.model.names
        self.classes = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)

    @torch.no_grad()
    def probs(self, crop, landmarks=None):
        if crop is None or crop.size == 0:
            return None
        res = self.model.predict(crop, imgsz=self.img_size, verbose=False, device=self.device)[0]
        return None if res.probs is None else res.probs.data.detach().cpu().numpy()


class LandmarkBackend:
    is_crop = False

    def __init__(self, weights, device, **kw):
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.device = device
        self.classes = ckpt["classes"]
        self.model = LandmarkMLP(in_dim=ckpt.get("in_dim", N_FEATURES),
                                 n_classes=len(self.classes),
                                 hidden=tuple(ckpt.get("hidden", (256, 128))))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()

    @torch.no_grad()
    def probs(self, crop, landmarks=None):
        if landmarks is None:
            return None
        x = torch.from_numpy(landmarks_to_features(landmarks))[None].to(self.device)
        return torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()


def build_backend(name: str, weights: str, device: str):
    if name == "yolo":
        return YoloBackend(weights, device)
    if name == "vit":
        return VitBackend(weights, device)
    return LandmarkBackend(weights, device)


def draw_ui(frame, letter, conf, tops, classes, text, fps_line, backend, stable, bbox=None):
    h, w = frame.shape[:2]
    if bbox is not None:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 220, 0) if stable else (0, 165, 255), 2, cv2.LINE_AA)

    lines = [(f"{letter}  {conf * 100:5.1f}%", (18, 12), 64, (90, 255, 90), 2)]
    y = 94
    for idx, p in tops:
        name = classes[idx] if idx < len(classes) else str(idx)
        lines.append((f"{letter_for(name)} {p * 100:4.1f}%", (20, y), 24, (210, 210, 210), 1))
        y += 28
    lines.append((fps_line, (20, h - 78), 20, (180, 220, 255), 1))
    lines.append((f"backend: {backend}", (20, h - 52), 20, (150, 150, 150), 1))
    lines.append((text[-max(8, w // 34):] if text else "_", (20, h - 22), 32, (255, 220, 120), 1))
    if not stable:
        lines.append(("...", (w - 74, 12), 28, (0, 180, 255), 1))
    return put_text(frame, lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Қазақ дактилі — нақты уақыт демосы")
    p.add_argument("--backend", choices=["vit", "yolo", "mediapipe"], default="vit")
    p.add_argument("--weights", default=None)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None)
    p.add_argument("--imgsz", type=int, default=IMG_SIZE)
    p.add_argument("--window", type=int, default=9)
    p.add_argument("--min-votes", type=int, default=5)
    p.add_argument("--hold", type=float, default=0.7)
    p.add_argument("--min-conf", type=float, default=0.45)
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--save", default=None)
    p.add_argument("--mirror", action="store_true")
    return p.parse_args(argv)


def default_weights(backend: str) -> str:
    return {"vit": "runs/vit/best.pt", "yolo": "runs/yolo/cls/weights/best.pt",
            "mediapipe": "runs/mediapipe/best.pt"}[backend]


def main(argv=None) -> int:
    args = parse_args(argv)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    weights = args.weights or default_weights(args.backend)
    if not Path(weights).exists():
        print(f"салмақтар жоқ: {weights}\nАлдымен ноутбукта модельді оқытыңыз.")
        return 2

    detector = HandDetector(static=False)
    backend = build_backend(args.backend, weights, device)
    classes = backend.classes
    smoother = Smoother(args.window, args.min_votes)

    if args.video:
        cap, delay = cv2.VideoCapture(args.video), 1
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        delay = 1
    if not cap.isOpened():
        print("камера/видео ашылмады")
        return 3

    text, last_letter, last_time = "", None, 0.0
    ema, frames, no_hand, t_infer = 0.0, 0, 0, 0.0
    writer, t_start = None, time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            if args.mirror:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()
            lm = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            crop = None
            bbox = None
            if lm is not None:
                bbox = landmarks_bbox(lm, frame.shape[1], frame.shape[0])
                if backend.is_crop:
                    crop = crop_square(frame, bbox)
            else:
                no_hand += 1
            probs = backend.probs(crop, lm)
            t_infer += time.perf_counter() - t0

            letter, conf, stable, tops = "?", 0.0, False, []
            if probs is not None:
                idx, conf, stable = smoother.update(probs)
                tops = top_k(probs, 3)
                letter = letter_for(classes[idx]) if idx < len(classes) else str(idx)
                if stable and conf >= args.min_conf:
                    now = time.perf_counter()
                    if letter != last_letter and now - last_time >= args.hold:
                        text += letter
                        last_letter, last_time = letter, now
                elif not stable:
                    last_letter = None
            else:
                smoother.reset()

            dt = (time.perf_counter() - t0) * 1000
            ema = dt if ema == 0 else 0.9 * ema + 0.1 * dt
            if args.benchmark:
                if frames >= args.benchmark:
                    break
                continue

            view = frame.copy()
            fps_line = f"FPS {1000 / ema if ema else 0:5.1f} | pipeline {ema:5.1f} ms | infer {t_infer / frames * 1000:5.1f} ms"
            view = draw_ui(view, letter, conf, tops, classes, text, fps_line, args.backend, stable, bbox)
            if args.save and writer is None:
                h_v, w_v = view.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w_v, h_v))
            if writer is not None:
                writer.write(view)
            cv2.imshow("Kazakh dactyl", view)

            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                text, last_letter = "", None
            elif key == 32:
                text += " "
            elif key in (8, 127):
                text = text[:-1]
            elif key == ord("s"):
                Path("runs").mkdir(exist_ok=True)
                cv2.imwrite(f"runs/shot_{frames:04d}.png", view)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        detector.close()

    total = time.perf_counter() - t_start
    print(f"кадрлар: {frames} | қол табылмады: {no_hand} ({100 * no_hand / max(1, frames):.1f} %)")
    print(f"орташа inference: {t_infer / max(1, frames) * 1000:.2f} мс | FPS: {frames / max(1e-6, total):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
