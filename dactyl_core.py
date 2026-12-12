"""
Общие компоненты проекта «Распознавание казахского дактильного алфавита».

Модуль намеренно НЕ содержит циклов обучения. Его задача — чтобы ноутбук
(kazakh_dactyl_training.ipynb) и демо реального времени (realtime_demo.py)
использовали один и тот же препроцессинг, одни и те же признаки MediaPipe
и одинаковую архитектуру моделей. Иначе возникает расхождение train/serve:
модель училась на одном распределении картинок, а на камере видит другое.

Содержит:
  * карту классов (папка датасета -> казахская буква);
  * torchvision-трансформы для train / eval (без горизонтального флипа!);
  * перевод landmarks MediaPipe Hands в вектор признаков;
  * MLP-классификатор по landmarks и фабрику ViT (timm);
  * сглаживатель предсказаний для реального времени;
  * отрисовку кириллицы на кадре (cv2.putText её не умеет);
  * хелперы замеров латентности.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Константы
# ---------------------------------------------------------------------------

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Кэши библиотек — внутри проекта
# ---------------------------------------------------------------------------
# В этой среде домашние каталоги (C:\Users\...\.cache) недоступны для записи:
# timm падал с PermissionError при скачивании предобученного ViT, matplotlib не мог
# сохранить кэш шрифтов, Ultralytics — settings.json. Перенаправляем всё в проект.

PROJECT_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_DIR / ".cache"


def setup_cache_dirs(root: str | Path | None = None) -> Path:
    """Выставляет HF_HOME / TORCH_HOME / MPLCONFIGDIR / YOLO_CONFIG_DIR в проект.

    Вызывается на импорте модуля: переменные должны быть заданы ДО первого
    импорта huggingface_hub / timm / ultralytics.
    """
    root = Path(root).resolve() if root else CACHE_DIR
    mapping = {
        "HF_HOME": root / "huggingface",
        "HF_HUB_CACHE": root / "huggingface" / "hub",
        "TORCH_HOME": root / "torch",
        "MPLCONFIGDIR": root / "matplotlib",
        "YOLO_CONFIG_DIR": root / "ultralytics",
    }
    for env, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env, str(path))

    # Windows/песочница: symlink- и shared-blob-механика HF падает на временных
    # каталогах, поэтому скачиваем напрямую в кэш.
    for env, value in (
        ("HF_HUB_DISABLE_XET", "1"),
        ("HF_HUB_DISABLE_SYMLINKS", "1"),
        ("HF_HUB_DISABLE_SHARED_BLOBS", "1"),
        ("GLOG_minloglevel", "2"),
        ("TF_CPP_MIN_LOG_LEVEL", "2"),
    ):
        os.environ.setdefault(env, value)
    return root


CACHE_DIR = setup_cache_dirs()

# 21 landmark * (x, y) + 21 * z + 5 изгибов пальцев + 4 дистанции + 3 угла
N_LANDMARK_FEATURES = 21 * 3 + 5 + 4 + 3  # = 75

# Индексы точек MediaPipe Hands
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
MIDDLE_MCP = 9

FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # большой
    (0, 5), (5, 6), (6, 7), (7, 8),            # указательный
    (5, 9), (9, 10), (10, 11), (11, 12),       # средний
    (9, 13), (13, 14), (14, 15), (15, 16),     # безымянный
    (13, 17), (17, 18), (18, 19), (19, 20),    # мизинец
    (0, 17),                                   # ребро ладони
)

# ---------------------------------------------------------------------------
# Классы и разбиение
# ---------------------------------------------------------------------------

DEFAULT_DATASET_DIR = Path(r"C:\Users\Kurmangali\Documents\dataset")

# Соответствие «имя папки датасета -> казахская буква» для вывода на экран.
# Список классов берётся из папок (см. discover_classes), а этот словарь нужен
# только для подписей: если папки здесь нет, покажется само имя папки.
#
# Пять кодов восстановлены по именам папок предположительно — поправьте,
# если знаете точное соответствие (на обучение это не влияет):
#   II=Ы, III=І, JI=Ъ, JU=Ь, Y=Ү (Ұ занят папкой UU)
CLASS_LABELS: dict[str, str] = {
    "A": "А",
    "AE": "Ә",
    "B": "Б",
    "C": "С",
    "CC": "Ц",
    "CH": "Ч",
    "D": "Д",
    "E": "Е",
    "EA": "Э",
    "F": "Ф",
    "G": "Г",
    "GG": "Ғ",
    "h": "Һ",
    "I": "И",
    "II": "Ы",
    "III": "І",
    "IO": "Ё",
    "IY": "Й",
    "J": "Ж",
    "JI": "Ъ",
    "JU": "Ь",
    "K": "К",
    "KK": "Қ",
    "L": "Л",
    "M": "М",
    "N": "Н",
    "NN": "Ң",
    "O": "О",
    "P": "П",
    "R": "Р",
    "SH": "Ш",
    "SHI": "Щ",
    "T": "Т",
    "U": "У",
    "UO": "Ө",
    "UU": "Ұ",
    "V": "В",
    "X": "Х",
    "Y": "Ү",
    "YA": "Я",
    "YU": "Ю",
    "Z": "З",
}

_UPPER_LABELS = {k.upper(): v for k, v in CLASS_LABELS.items()}


def letter_for(class_name: str) -> str:
    """Имя папки -> казахская буква (регистронезависимо, с fallback)."""
    name = str(class_name)
    return CLASS_LABELS.get(name) or _UPPER_LABELS.get(name.upper(), name)


def discover_classes(dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> list[str]:
    """Список классов = имена подпапок датасета, регистронезависимая сортировка.

    Порядок фиксируется один раз: он же становится порядком индексов классов
    в чекпоинтах ViT/MLP, поэтому менять его между обучением и инференсом нельзя.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Не найдена папка датасета: {root.resolve()}")
    return sorted((p.name for p in root.iterdir() if p.is_dir()), key=str.upper)


def load_label_map(dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> dict[str, str]:
    """{имя_папки: казахская_буква} по содержимому папки датасета."""
    return {cls: letter_for(cls) for cls in discover_classes(dataset_dir)}


def load_splits(splits_csv: str | Path = "runs/splits.csv") -> "object":
    """Читает splits.csv (path,label,split) и возвращает DataFrame."""
    import pandas as pd

    df = pd.read_csv(Path(splits_csv))
    missing = {"path", "label", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"{splits_csv}: нет колонок {missing}")
    return df


def save_classes(classes: list[str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_classes(path: str | Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Препроцессинг
# ---------------------------------------------------------------------------


class RandomJPEG:
    """Имитация JPEG-артефактов веб-камеры (сжатие/блочность)."""

    def __init__(self, quality: tuple[int, int] = (55, 95), p: float = 0.25):
        self.quality = quality
        self.p = float(p)

    def __call__(self, img):
        import io
        import random

        from PIL import Image

        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_train_transform(img_size: int = IMG_SIZE, strong: bool = True):
    """Аугментации для обучения.

    ВАЖНО: никакого HorizontalFlip и больших поворотов — для дактиля
    ориентация кисти является частью класса, а зеркало превращает правую
    руку в левую. Всё остальное имитирует реальную камеру: масштаб, ракурс,
    свет, шум сенсора, JPEG-сжатие и случайные перекрытия.

    strong=True — расширенный набор (для маленького датасета с почти-
    дубликатами кадров это основной способ бороться с переобучением).
    """
    from torchvision import transforms as T

    if not strong:
        return T.Compose(
            [
                T.RandomResizedCrop(
                    img_size, scale=(0.80, 1.0), ratio=(0.92, 1.08), antialias=True
                ),
                T.RandomRotation(degrees=10, fill=0),
                T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.03),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.25),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                T.RandomErasing(p=0.15, scale=(0.02, 0.08), value="random"),
            ]
        )

    return T.Compose(
        [
            # масштаб/кадрирование: кисть может занимать разную долю кадра
            T.RandomResizedCrop(
                img_size, scale=(0.65, 1.0), ratio=(0.85, 1.18), antialias=True
            ),
            # сдвиг, наклон, небольшой поворот и сжатие — ракурс камеры
            T.RandomApply(
                [
                    T.RandomAffine(
                        degrees=12,
                        translate=(0.06, 0.06),
                        scale=(0.90, 1.12),
                        shear=6,
                        fill=0,
                    )
                ],
                p=0.7,
            ),
            # перспектива: камера не строго перпендикулярна ладони
            T.RandomPerspective(distortion_scale=0.12, p=0.25, fill=0),
            # RandAugment без отражений: цвет/резкость/поворот/сдвиг
            T.RandomApply([T.RandAugment(num_ops=2, magnitude=5)], p=0.5),
            T.ColorJitter(brightness=0.40, contrast=0.40, saturation=0.35, hue=0.04),
            T.RandomGrayscale(p=0.05),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.6))], p=0.30),
            RandomJPEG(quality=(55, 95), p=0.25),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            T.RandomErasing(p=0.30, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
        ]
    )


def build_eval_transform(img_size: int = IMG_SIZE):
    """Детерминированный препроцессинг: тот же, что используется на камере."""
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize((img_size, img_size), antialias=True),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def crop_square(frame: np.ndarray, bbox, pad: float = 0.10) -> np.ndarray:
    """Вырезает квадратный ROI вокруг bbox (x0, y0, x1, y1) с отступом.

    Квадрат нужен, чтобы пропорции кисти не искажались при Resize.
    """
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    side = max(side, 16.0)
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))

    # добиваем отступом за границы кадра, а не обрезаем (иначе съезжает центр)
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - w), max(0, y1 - h)
    if left or top or right or bottom:
        frame = cv2.copyMakeBorder(
            frame, top, bottom, left, right, cv2.BORDER_REPLICATE
        )
        x0, x1 = x0 + left, x1 + left
        y0, y1 = y0 + top, y1 + top
    crop = frame[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0:
        return frame
    return crop


# ---------------------------------------------------------------------------
# Признаки MediaPipe Hands
# ---------------------------------------------------------------------------


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Угол ABC в радианах, нормированный в [0, 1]."""
    ba, bc = a - b, c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos = float(np.dot(ba, bc)) / denom
    return float(np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi)


def landmarks_to_features(landmarks: np.ndarray) -> np.ndarray:
    """(21, 3) landmarks -> вектор N_LANDMARK_FEATURES.

    Нормализация делает признаки устойчивыми к положению кисти в кадре
    и к её размеру:
      * переносим начало координат в запястье;
      * делим на длину «запястье -> основание среднего пальца»;
      * z масштабируем той же величиной.
    Поворот НЕ выравниваем: для дактиля наклон кисти информативен,
    а его компенсация может склеить разные буквы.
    """
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape == (21, 3):
        xy = lm[:, :2]
        z = lm[:, 2]
    elif lm.shape == (21, 2):
        xy = lm
        z = np.zeros(21, dtype=np.float32)
    else:
        raise ValueError(f"Ожидалось (21, 2) или (21, 3), получено {lm.shape}")

    rel = xy - xy[WRIST]
    scale = float(np.linalg.norm(rel[MIDDLE_MCP]))
    if scale < 1e-4:
        scale = float(np.max(np.linalg.norm(rel, axis=1))) + 1e-4
    rel = rel / scale
    z = (z - z[WRIST]) / scale

    coords = np.concatenate([rel.reshape(-1), z.reshape(-1)]).astype(np.float32)

    curls = np.array(
        [_angle(rel[mcp], rel[pip], rel[tip]) for mcp, pip, _dip, tip in FINGERS.values()],
        dtype=np.float32,
    )
    dists = np.array(
        [np.linalg.norm(rel[tip] - rel[THUMB_TIP]) for tip in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)],
        dtype=np.float32,
    )
    v = {}
    for name, (_mcp, _pip, _dip, tip) in FINGERS.items():
        vec = rel[tip] - rel[WRIST]
        v[name] = vec / (np.linalg.norm(vec) + 1e-8)
    spread = np.array(
        [
            _angle(v["index"], np.zeros(2, np.float32), v["middle"]),
            _angle(v["middle"], np.zeros(2, np.float32), v["ring"]),
            _angle(v["ring"], np.zeros(2, np.float32), v["pinky"]),
        ],
        dtype=np.float32,
    )

    feats = np.concatenate([coords, curls, dists, spread]).astype(np.float32)
    assert feats.shape[0] == N_LANDMARK_FEATURES, feats.shape
    return feats


def landmarks_bbox(landmarks: np.ndarray, width: int, height: int, pad: float = 0.35):
    """bbox кисти (x0, y0, x1, y1) в пикселях по landmarks.

    Нужен, чтобы вырезать ROI для YOLO/ViT-классификаторов: они обучены
    на плотных кропах кисти, а не на полном кадре.
    """
    lm = np.asarray(landmarks, dtype=np.float32)
    xs = lm[:, 0] * width
    ys = lm[:, 1] * height
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad)
    side = max(side, 32.0)
    return (cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0)


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray, color=(80, 220, 255)):
    """Рисует скелет кисти поверх кадра (для отладки/демо)."""
    h, w = frame.shape[:2]
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 0, 255), -1, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Детектор кисти MediaPipe (Solutions 0.10.x и Tasks 1.x)
# ---------------------------------------------------------------------------

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = PROJECT_DIR / "models" / "hand_landmarker.task"


def ensure_hand_model(
    path: str | Path | None = None, url: str = HAND_MODEL_URL
) -> Path:
    """Скачивает модель HandLandmarker (.task) в models/, если её ещё нет.

    MediaPipe 1.x удалил старый API `mp.solutions`, поэтому Tasks-бэкенду нужен
    файл модели. Он небольшой (~7.8 МБ) и кэшируется в проекте.
    """
    env_path = os.environ.get("DACTYL_HAND_MODEL")
    target = Path(path or env_path or HAND_MODEL_PATH)
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    print(f"скачиваю модель MediaPipe HandLandmarker -> {target}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(target)
    print(f"готово: {target.stat().st_size / 1e6:.1f} MB")
    return target


class HandLandmarkDetector:
    """Единый интерфейс поверх MediaPipe: legacy `mp.solutions` или Tasks API.

    MediaPipe 0.10.x: mp.solutions.hands.Hands.
    MediaPipe 1.x:   mp.tasks.vision.HandLandmarker (legacy API удалён).

    Возвращает (21, 3) нормализованных координат кисти или None.
    """

    def __init__(
        self,
        static_image_mode: bool = True,
        max_hands: int = 1,
        min_conf: float = 0.3,
        model_complexity: int = 1,
        fps: float = 30.0,
        model_path: str | Path | None = None,
    ):
        import mediapipe as mp

        self._mp = mp
        self.static = bool(static_image_mode)
        self._fps = float(fps)
        self._ts = 0
        self._hands = None
        self._landmarker = None

        if hasattr(mp, "solutions") and hasattr(getattr(mp, "solutions"), "hands"):
            self.backend = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=self.static,
                max_num_hands=max_hands,
                model_complexity=model_complexity,
                min_detection_confidence=min_conf,
                min_tracking_confidence=0.5,
            )
            return

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.backend = "tasks"
        path = ensure_hand_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=(
                vision.RunningMode.IMAGE
                if self.static
                else vision.RunningMode.VIDEO
            ),
            num_hands=max_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb: np.ndarray):
        """rgb: HxWx3 uint8 RGB. Возвращает (21, 3) float32 или None."""
        rgb = np.ascontiguousarray(rgb)

        if self._hands is not None:
            res = self._hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None
            pts = res.multi_hand_landmarks[0].landmark
            return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb
        )
        if self.static:
            res = self._landmarker.detect(image)
        else:
            self._ts += int(1000 / max(1.0, self._fps))
            res = self._landmarker.detect_for_video(image, self._ts)

        if not res.hand_landmarks:
            return None
        pts = res.hand_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)

    def close(self) -> None:
        for obj in (self._hands, self._landmarker):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._hands = None
        self._landmarker = None


# ---------------------------------------------------------------------------
# Модели
# ---------------------------------------------------------------------------


class LandmarkMLP(nn.Module):
    """Небольшой MLP по признакам MediaPipe.

    Нормировка (mean/scale) хранится внутри модуля буферами, поэтому
    чекпоинт самодостаточен и в демо не нужно тащить StandardScaler.
    """

    def __init__(
        self,
        in_dim: int = N_LANDMARK_FEATURES,
        n_classes: int = 42,
        hidden: tuple[int, ...] = (256, 128),
        p: float = 0.25,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(p)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_scale", torch.ones(in_dim))

    def set_norm(self, mean: np.ndarray, scale: np.ndarray) -> None:
        self.x_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.x_scale.copy_(
            torch.as_tensor(scale, dtype=torch.float32).clamp_min(1e-3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.x_mean) / self.x_scale)


def build_vit(
    backbone: str = "vit_small_patch16_224.augreg_in1k",
    num_classes: int = 42,
    pretrained: bool = True,
    img_size: int = IMG_SIZE,
    drop_rate: float = 0.10,
    drop_path_rate: float = 0.10,
):
    """Фабрика Vision Transformer из timm."""
    import timm

    return timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    """Загружает наш чекпоинт-словарь (state_dict + метаданные)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"{path}: это не наш чекпоинт (нет 'state_dict')")
    return ckpt


# ---------------------------------------------------------------------------
# Сглаживание и постобработка
# ---------------------------------------------------------------------------


class PredictionSmoother:
    """Скользящее среднее вероятностей + требование стабильности.

    Одиночный кадр шумит (дрожание руки, автофокус), поэтому буква
    «фиксируется» только если последние min_votes кадров согласованы.
    """

    def __init__(self, window: int = 9, min_votes: int = 5):
        self.window = int(window)
        self.min_votes = int(min_votes)
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._buf.clear()

    def update(self, probs: np.ndarray):
        p = np.asarray(probs, dtype=np.float32).ravel()
        self._buf.append(p)
        avg = np.mean(np.stack(list(self._buf)), axis=0)
        idx = int(avg.argmax())
        conf = float(avg[idx])
        votes = sum(int(np.argmax(q)) == idx for q in self._buf)
        stable = votes >= min(self.min_votes, len(self._buf))
        return idx, conf, stable


def top_k(probs: np.ndarray, k: int = 3):
    p = np.asarray(probs, dtype=np.float32).ravel()
    idx = np.argsort(-p)[:k]
    return [(int(i), float(p[i])) for i in idx]


# ---------------------------------------------------------------------------
# Отрисовка кириллицы
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[int, object] = {}


def get_font(size: int = 40):
    """TTF-шрифт с казахской кириллицей (DejaVuSans / Arial)."""
    from PIL import ImageFont

    size = int(size)
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    candidates: list[Path] = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
    except Exception:
        pass
    candidates += [
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font = None
    for c in candidates:
        try:
            if c.exists():
                font = ImageFont.truetype(str(c), size)
                break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def put_text_ru(
    img_bgr: np.ndarray,
    text: str,
    org: tuple[int, int],
    size: int = 40,
    color=(120, 255, 120),
    stroke: int = 2,
) -> np.ndarray:
    """Пишет кириллицу на кадр через PIL (cv2.putText её не поддерживает)."""
    return put_lines_ru(img_bgr, [(text, org, size, color, stroke)])


def put_lines_ru(img_bgr: np.ndarray, lines) -> np.ndarray:
    """Рисует несколько строк кириллицей за одно BGR->PIL->BGR преобразование.

    lines: список кортежей (text, (x, y), size, color, stroke).
    Дешевле, чем вызывать put_text_ru несколько раз на каждый кадр.
    """
    from PIL import Image, ImageDraw

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for text, org, size, color, stroke in lines:
        draw.text(
            (int(org[0]), int(org[1])),
            str(text),
            font=get_font(size),
            fill=tuple(int(c) for c in color),
            stroke_width=int(stroke),
            stroke_fill=(0, 0, 0),
        )
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Замеры
# ---------------------------------------------------------------------------


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(fn, warmup: int = 15, iters: int = 60) -> float:
    """Возвращает среднее время вызова в миллисекундах (batch = 1)."""
    for _ in range(warmup):
        fn()
    sync_cuda()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync_cuda()
    return (time.perf_counter() - t0) / max(1, iters) * 1000.0


def model_size_mb(model: nn.Module) -> float:
    n = sum(p.numel() * p.element_size() for p in model.parameters())
    n += sum(b.numel() * b.element_size() for b in model.buffers())
    return n / 1024**2


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
