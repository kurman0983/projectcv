#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Демо распознавания казахского дактиля в реальном времени.

Три взаимозаменяемых бэкенда, одна и та же логика ROI/сглаживания/UI:
    mediapipe  — landmarks -> MLP (самый быстрый, но зависит от качества детектора)
    yolo       — YOLO11-cls по кропу кисти
    vit        — Vision Transformer (timm) по кропу кисти

Примеры:
    python realtime_demo.py --backend mediapipe --weights runs/mediapipe/best.pt
    python realtime_demo.py --backend vit  --weights runs/vit/best.pt
    python realtime_demo.py --backend yolo --weights runs/yolo/yolo11n_cls/weights/best.pt
    python realtime_demo.py --backend vit --weights runs/vit/best.pt --benchmark 300

Управление в окне:
    q / Esc — выход        c — очистить текст        Space — пробел
    Backspace — удалить символ        s — сохранить кадр в runs/screenshots
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import dactyl_core as dc

WINDOW = "Kazakh dactyl | realtime"


# ---------------------------------------------------------------------------
# Детектор кисти (MediaPipe) — общий источник ROI для всех бэкендов
# ---------------------------------------------------------------------------


class HandDetector:
    """Обёртка над dactyl_core.HandLandmarkDetector (Solutions или Tasks API)."""

    def __init__(self, max_hands: int = 1, min_conf: float = 0.4, complexity: int = 1,
                 model_path: str | None = None):
        self._det = dc.HandLandmarkDetector(
            static_image_mode=False,
            max_hands=max_hands,
            min_conf=min_conf,
            model_complexity=complexity,
            model_path=model_path,
        )
        self.backend = self._det.backend

    def detect(self, frame_bgr: np.ndarray):
        """Возвращает (landmarks (21,3) | None, bbox | None)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        lm = self._det.process(rgb)
        if lm is None:
            return None, None
        return lm, dc.landmarks_bbox(lm, w, h, pad=0.35)

    def close(self) -> None:
        self._det.close()


# ---------------------------------------------------------------------------
# Бэкенды
# ---------------------------------------------------------------------------


class MediaPipeBackend:
    name = "mediapipe"

    def __init__(self, weights: str, classes: list[str], device: str = "cpu", **kw):
        ckpt = dc.load_checkpoint(weights, device="cpu")
        n = len(ckpt.get("classes", classes))
        self.model = dc.LandmarkMLP(
            in_dim=ckpt.get("in_dim", dc.N_LANDMARK_FEATURES),
            n_classes=n,
            hidden=tuple(ckpt.get("hidden", (256, 128))),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.classes = ckpt.get("classes", classes)
        self.device = device

    @torch.no_grad()
    def probs(self, frame_bgr, crop_bgr, landmarks) -> np.ndarray | None:
        if landmarks is None:
            return None
        x = torch.from_numpy(dc.landmarks_to_features(landmarks))[None]
        logits = self.model(x.to(self.device))
        return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()


class TorchCropBackend:
    """Общая база для моделей, которые классифицируют кроп кисти."""

    is_crop_model = True

    def __init__(self, weights: str, classes: list[str], device: str, img_size: int):
        self.device = device
        self.img_size = img_size
        self.transform = dc.build_eval_transform(img_size)
        self.classes = classes

    def _prep(self, crop_bgr: np.ndarray) -> torch.Tensor:
        from PIL import Image

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def probs(self, frame_bgr, crop_bgr, landmarks) -> np.ndarray | None:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        x = self._prep(crop_bgr)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            logits = self.model(x)
        return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()


class VitBackend(TorchCropBackend):
    name = "vit"

    def __init__(self, weights: str, classes: list[str], device: str, img_size: int = dc.IMG_SIZE, **kw):
        ckpt = dc.load_checkpoint(weights, device="cpu")
        self.classes = ckpt.get("classes", classes)
        self.img_size = int(ckpt.get("img_size", img_size))
        super().__init__(weights, self.classes, device, self.img_size)
        self.model = dc.build_vit(
            backbone=ckpt.get("backbone", "vit_small_patch16_224.augreg_in1k"),
            num_classes=len(self.classes),
            pretrained=False,
            img_size=self.img_size,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()


class YoloBackend:
    name = "yolo"
    is_crop_model = True

    def __init__(self, weights: str, classes: list[str], device: str, img_size: int = dc.IMG_SIZE, **kw):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        names = self.model.names
        if isinstance(names, dict):
            self.names = [names[i] for i in range(len(names))]
        else:
            self.names = list(names)
        self.device = "cpu" if device == "cpu" else 0
        self.img_size = img_size
        self.task = getattr(self.model, "task", "classify")

    @torch.no_grad()
    def probs(self, frame_bgr, crop_bgr, landmarks) -> np.ndarray | None:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        res = self.model.predict(
            crop_bgr, imgsz=self.img_size, verbose=False, device=self.device
        )[0]
        if res.probs is None:  # на всякий случай: детекционная модель
            return None
        return res.probs.data.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Утилиты UI
# ---------------------------------------------------------------------------


def _fps_str(ema_ms: float, infer_ms: float) -> str:
    fps = 1000.0 / ema_ms if ema_ms > 0 else 0.0
    return f"FPS {fps:5.1f} | pipeline {ema_ms:5.1f} ms | model {infer_ms:5.1f} ms"


def draw_ui(frame, letter, conf, tops, classes, text, fps_line, backend, stable, bbox=None):
    h, w = frame.shape[:2]
    if bbox is not None:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        color = (0, 220, 0) if stable else (0, 165, 255)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)

    # всё текстовое — одним проходом PIL, иначе на каждый кадр 4-5 конвертаций
    lines = [(f"{letter}  {conf * 100:5.1f}%", (18, 14), 64, (90, 255, 90), 2)]
    y = 96
    for idx, p in tops:
        name = classes[idx] if idx < len(classes) else str(idx)
        lines.append((f"{name} {p * 100:4.1f}%", (20, y), 24, (205, 205, 205), 1))
        y += 28

    lines.append((fps_line, (20, h - 78), 20, (180, 220, 255), 1))
    lines.append((f"backend: {backend}", (20, h - 52), 20, (150, 150, 150), 1))

    max_chars = max(8, w // 34)
    line = text[-max_chars:] if text else "_"
    lines.append((line, (20, h - 22), 32, (255, 220, 120), 1))
    if not stable:
        lines.append(("...", (w - 74, 14), 28, (0, 180, 255), 1))
    return dc.put_lines_ru(frame, lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Realtime Kazakh dactyl demo")
    p.add_argument("--backend", choices=["mediapipe", "yolo", "vit"], default="mediapipe")
    p.add_argument("--weights", default=None, help="путь к чекпоинту модели")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None, help="видеофайл вместо камеры")
    p.add_argument("--imgsz", type=int, default=dc.IMG_SIZE)
    p.add_argument("--window", type=int, default=9, help="окно сглаживания, кадров")
    p.add_argument("--min-votes", type=int, default=5, help="сколько кадров должно совпасть")
    p.add_argument("--hold", type=float, default=0.7, help="сек удержания для автозаписи буквы")
    p.add_argument("--min-conf", type=float, default=0.45, help="порог уверенности для автозаписи")
    p.add_argument("--mirror", action="store_true", help="зеркалить кадр (меняет жесты! см. README)")
    p.add_argument("--save", default=None, help="записать аннотированное видео в файл")
    p.add_argument("--benchmark", type=int, default=0, help="N кадров без окна, только цифры")
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--no-hands-ui", action="store_true", help="не рисовать скелет")
    p.add_argument("--hand-model", default=None,
                   help="путь к hand_landmarker.task (для MediaPipe Tasks, по умолчанию models/)")
    return p.parse_args(argv)


def default_weights(backend: str) -> str:
    if backend == "yolo":
        # новая раскладка Ultralytics, а также старая (project был относительным
        # и попадал под runs/classify/...), чтобы уже обученные веса не пропадали
        candidates = [
            "runs/yolo/yolo11n_cls/weights/best.pt",
            "runs/classify/runs/yolo/yolo11n_cls/weights/best.pt",
        ]
        for path in candidates:
            if Path(path).exists():
                return path
        return candidates[0]
    if backend == "vit":
        return "runs/vit/best.pt"
    return "runs/mediapipe/best.pt"


def main(argv=None) -> int:
    args = parse_args(argv)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # подписи классов берём из dactyl_core.CLASS_LABELS, сам датасет для демо не нужен
    classes = sorted(dc.CLASS_LABELS, key=str.upper)

    weights = args.weights or default_weights(args.backend)
    if not Path(weights).exists():
        print(f"[!] Нет файла весов: {weights}\n    Сначала обучите модель в ноутбуке.")
        return 2

    detector = HandDetector(model_path=args.hand_model)
    kwargs = dict(weights=weights, classes=classes, device=device, img_size=args.imgsz)
    if args.backend == "mediapipe":
        backend = MediaPipeBackend(**kwargs)
    elif args.backend == "vit":
        backend = VitBackend(**kwargs)
    else:
        backend = YoloBackend(**kwargs)

    # имена классов (папки) -> казахские буквы
    names = getattr(backend, "classes", None) or getattr(backend, "names", classes)
    display = [dc.letter_for(n) for n in names]

    smoother = dc.PredictionSmoother(window=args.window, min_votes=args.min_votes)

    # источник кадров
    if args.video:
        cap = cv2.VideoCapture(args.video)
        delay = 1
    else:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(args.camera)
        else:
            cap = cv2.VideoCapture(args.camera)
        delay = 1
    if not cap.isOpened():
        print("[!] Не удалось открыть источник видео")
        return 3

    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)

    text = ""
    last_letter, last_time = None, 0.0
    unstable_since = None
    ema_frame, ema_infer = 0.0, 0.0
    shot = 0
    frames = 0
    stats = {"frames": 0, "no_hand": 0, "t_frame": 0.0, "t_infer": 0.0}
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1

            if args.mirror:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()
            landmarks, bbox = detector.detect(frame)
            crop = None
            if landmarks is not None and getattr(backend, "is_crop_model", False):
                crop = dc.crop_square(frame, bbox, pad=0.10)

            p = backend.probs(frame, crop, landmarks)
            t1 = time.perf_counter()

            stats["t_infer"] += t1 - t0
            stats["frames"] += 1
            if landmarks is None:
                stats["no_hand"] += 1

            stable, letter, conf, tops = False, "?", 0.0, []
            now = time.perf_counter()
            if p is not None:
                idx, conf, stable = smoother.update(p)
                tops = dc.top_k(p, 3)
                letter = display[idx] if idx < len(display) else str(idx)
                if stable and conf >= args.min_conf:
                    unstable_since = None
                    if letter != last_letter and (now - last_time) >= args.hold:
                        text += letter
                        last_letter, last_time = letter, now
                else:
                    # сбрасываем «последнюю букву» только если жест реально ушёл,
                    # а не на один шумный кадр
                    if unstable_since is None:
                        unstable_since = now
                    elif now - unstable_since > 0.35:
                        last_letter = None
            else:
                smoother.reset()
                last_letter = None
                unstable_since = None

            dt = (time.perf_counter() - t0) * 1000.0
            stats["t_frame"] += dt
            ema_frame = dt if ema_frame == 0 else 0.9 * ema_frame + 0.1 * dt
            ema_infer = (t1 - t0) * 1000.0 if ema_infer == 0 else 0.9 * ema_infer + 0.1 * (t1 - t0) * 1000.0

            if args.benchmark:
                if frames >= args.benchmark:
                    break
                continue

            view = frame.copy()
            if landmarks is not None and not args.no_hands_ui:
                dc.draw_landmarks(view, landmarks)
            view = draw_ui(view, letter, conf, tops, display, text,
                           _fps_str(ema_frame, ema_infer), args.backend, stable, bbox)

            if view.shape[1] > args.max_width:
                scale = args.max_width / view.shape[1]
                view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            if args.save and writer is None:
                h_v, w_v = view.shape[:2]
                writer = cv2.VideoWriter(
                    args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w_v, h_v)
                )
            if writer is not None:
                writer.write(view)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                text, last_letter = "", None
            elif key == 32:
                text += " "
            elif key in (8, 127):
                text = text[:-1]
            elif key == ord("s"):
                shot += 1
                Path("runs/screenshots").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(f"runs/screenshots/shot_{shot:03d}.png", view)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        detector.close()

    total = time.perf_counter() - t_start
    n = max(1, stats["frames"])
    print("=" * 62)
    print(f"backend            : {args.backend}")
    print(f"кадров обработано  : {stats['frames']}")
    print(f"без руки           : {stats['no_hand']} ({100 * stats['no_hand'] / n:.1f}%)")
    if args.benchmark:
        print(f"средний pipeline   : {stats['t_frame'] / n:.2f} ms (всего {total:.1f} s)")
        print(f"средний infer      : {stats['t_infer'] / n * 1000:.2f} ms")
        print(f"FPS (с камерой)    : {stats['frames'] / total:.1f}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
