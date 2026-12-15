#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Қазақ дактилін нақты уақытта тану — дербес демо.

Іске қосу:
    python realtime_demo.py --backend vit --weights runs/vit/best.pt
    python realtime_demo.py --backend yolo --weights runs/yolo/cls/weights/best.pt
    python realtime_demo.py --backend mediapipe --weights runs/mediapipe/best.pt

Экранда тек болжанған әріп көрсетіледі. q — шығу, s — кадр сақтау.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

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

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_PATH = Path("models/hand_landmarker.task")


def letter_for(name) -> str:
    return LETTERS.get(str(name), LETTERS.get(str(name).upper(), str(name)))


def build_eval_transform(size: int = IMG_SIZE):
    from torchvision import transforms as T

    return T.Compose([T.Resize((size, size), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])


def _angle(a, b, c):
    ba, bc = a - b, c - b
    cos = float(np.dot(ba, bc)) / (float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi)


def landmarks_to_features(lm) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float32)
    rel = lm[:, :2] - lm[0, :2]
    scale = float(np.linalg.norm(rel[9]))
    if scale < 1e-4:
        scale = float(np.max(np.linalg.norm(rel, axis=1))) + 1e-4
    rel = rel / scale
    z = (lm[:, 2] - lm[0, 2]) / scale
    fingers = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
               "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
    curls = np.array([_angle(rel[m], rel[p], rel[t]) for m, p, _d, t in fingers.values()], np.float32)
    dists = np.array([np.linalg.norm(rel[t] - rel[4]) for t in (8, 12, 16, 20)], np.float32)
    v = {k: (rel[t] - rel[0]) / (np.linalg.norm(rel[t] - rel[0]) + 1e-8) for k, (_m, _p, _d, t) in fingers.items()}
    spread = np.array([_angle(v["index"], np.zeros(2, np.float32), v["middle"]),
                       _angle(v["middle"], np.zeros(2, np.float32), v["ring"]),
                       _angle(v["ring"], np.zeros(2, np.float32), v["pinky"])], np.float32)
    return np.concatenate([rel.reshape(-1), z, curls, dists, spread]).astype(np.float32)


class LandmarkMLP(nn.Module):
    def __init__(self, in_dim: int = N_FEATURES, n_classes: int = 42, hidden=(256, 128)):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.25)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_scale", torch.ones(in_dim))

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_scale)


def build_vit(backbone: str, n_classes: int, img_size: int = IMG_SIZE):
    import timm

    return timm.create_model(backbone, pretrained=False, num_classes=n_classes, img_size=img_size)


def ensure_hand_model() -> Path:
    target = Path(os.environ.get("DACTYL_HAND_MODEL") or HAND_MODEL_PATH)
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
    tmp.replace(target)
    return target


class HandDetector:
    def __init__(self, min_conf: float = 0.3, fps: float = 30.0):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp, self.fps, self.ts = mp, fps, 0
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self.ts += int(1000 / max(1.0, self.fps))
        res = self.landmarker.detect_for_video(image, self.ts)
        return None if not res.hand_landmarks else np.array(
            [[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)

    def close(self):
        try:
            self.landmarker.close()
        except Exception:
            pass


def landmarks_bbox(lm, width: int, height: int, pad: float = 0.35):
    xs, ys = lm[:, 0] * width, lm[:, 1] * height
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad), 32.0)
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def crop_square(frame, bbox, pad: float = 0.10):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    x0, y0, x1, y1 = int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - w), max(0, y1 - h)
    frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return frame[max(0, y0 + top):max(0, y1 + top), max(0, x0 + left):max(0, x1 + left)]


def put_text(img, text, org, size=180, color=(90, 255, 90)):
    from PIL import Image, ImageDraw, ImageFont

    for font_path in (Path("C:/Windows/Fonts/DejaVuSans.ttf"), Path("C:/Windows/Fonts/arial.ttf")):
        if font_path.exists():
            try:
                font = ImageFont.truetype(str(font_path), int(size))
                break
            except Exception:
                continue
    else:
        font = ImageFont.load_default()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text((int(org[0]), int(org[1])), str(text), font=font,
                             fill=tuple(int(c) for c in color), stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class VitBackend:
    is_crop = True

    def __init__(self, weights, device):
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.classes = ckpt["classes"]
        self.img_size = ckpt.get("img_size", IMG_SIZE)
        self.transform = build_eval_transform(self.img_size)
        self.model = build_vit(ckpt.get("backbone", "vit_small_patch16_224.augreg_in1k"),
                               len(self.classes), self.img_size)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def probs(self, crop):
        from PIL import Image

        x = self.transform(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(self.device).startswith("cuda")):
            logits = self.model(x)
        return torch.softmax(logits.float(), 1)[0].cpu().numpy()


class YoloBackend:
    is_crop = True

    def __init__(self, weights, device):
        from ultralytics import YOLO

        self.device = "cpu" if device == "cpu" else 0
        self.model = YOLO(str(weights))
        names = self.model.names
        self.classes = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)

    def probs(self, crop):
        res = self.model.predict(crop, imgsz=IMG_SIZE, verbose=False, device=self.device)[0]
        return None if res.probs is None else res.probs.data.detach().cpu().numpy()


class LandmarkBackend:
    is_crop = False

    def __init__(self, weights, device):
        ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.classes = ckpt["classes"]
        self.model = LandmarkMLP(in_dim=ckpt.get("in_dim", N_FEATURES), n_classes=len(self.classes),
                                 hidden=tuple(ckpt.get("hidden", (256, 128))))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def probs(self, landmarks):
        x = torch.from_numpy(landmarks_to_features(landmarks))[None].to(self.device)
        return torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()


def build_backend(name, weights, device):
    return {"yolo": YoloBackend, "vit": VitBackend, "mediapipe": LandmarkBackend}[name](weights, device)


def default_weights(backend: str) -> str:
    return {"vit": "runs/vit/best.pt", "yolo": "runs/yolo/cls/weights/best.pt",
            "mediapipe": "runs/mediapipe/best.pt"}[backend]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Қазақ дактилі — нақты уақыт демосы")
    p.add_argument("--backend", choices=["vit", "yolo", "mediapipe"], default="vit")
    p.add_argument("--weights", default=None)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--benchmark", type=int, default=0, help="N кадрдан кейін тоқтап, FPS көрсету")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    weights = args.weights or default_weights(args.backend)
    if not Path(weights).exists():
        print(f"салмақтар жоқ: {weights}\nАлдымен ноутбукта модельді оқытыңыз.")
        return 2

    detector = HandDetector()
    backend = build_backend(args.backend, weights, device)
    classes = backend.classes
    buf = deque(maxlen=9)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("камера ашылмады")
        return 3

    frames, no_hand, t_infer = 0, 0, 0.0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1

            t0 = time.perf_counter()
            lm = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            probs = None
            if lm is not None:
                bbox = landmarks_bbox(lm, frame.shape[1], frame.shape[0])
                probs = backend.probs(crop_square(frame, bbox) if backend.is_crop else lm)
            else:
                no_hand += 1
            t_infer += time.perf_counter() - t0

            letter = "?"
            if probs is not None:
                buf.append(probs)
                idx = int(np.mean(np.stack(list(buf)), axis=0).argmax())
                letter = letter_for(classes[idx]) if idx < len(classes) else str(idx)
            else:
                buf.clear()

            if args.benchmark:
                if frames >= args.benchmark:
                    break
                continue

            h, w = frame.shape[:2]
            size = max(40, min(w, h) // 3)
            view = put_text(frame, letter, (w // 2 - size // 3, h // 2 - size // 2), size)
            cv2.imshow("Kazakh dactyl", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                Path("runs").mkdir(exist_ok=True)
                cv2.imwrite(f"runs/shot_{frames:04d}.png", view)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()

    total = time.perf_counter() - t_start
    print(f"кадрлар: {frames} | қол табылмады: {no_hand} ({100 * no_hand / max(1, frames):.1f} %)")
    print(f"орташа inference: {t_infer / max(1, frames) * 1000:.2f} мс | FPS: {frames / max(1e-6, total):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
