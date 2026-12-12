"""Streamlit-приложение: распознавание казахского дактиля с веб-камеры.

Положите файл рядом с dactyl_core.py и запустите из папки проекта:

    python -m streamlit run app.py

Модели берутся из runs/ (YOLO, ViT, MediaPipe+MLP), камера читается напрямую
через OpenCV, поэтому приложение работает только локально.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

import dactyl_core as dc

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_VIT_BACKBONE = "vit_small_patch16_224.augreg_in1k"

BACKENDS = {
    "yolo": "YOLO11n-cls (быстрая CNN)",
    "vit": "ViT-S/16 (самая точная)",
    "mediapipe": "MediaPipe + MLP (самая быстрая)",
}

st.set_page_config(page_title="Real time", layout="wide")


# ----------------------------------------------------------------------------
# Загрузка моделей
# ----------------------------------------------------------------------------
def find_weights(backend: str) -> Path | None:
    runs = ROOT / "runs"
    if backend == "mediapipe":
        cands = [runs / "mediapipe" / "best.pt"]
    elif backend == "vit":
        cands = [runs / "vit" / "best.pt"]
    else:
        cands = sorted(
            (
                p
                for p in runs.rglob("best.pt")
                if p.parent.name == "weights"
                and "vit" not in p.parts
                and "mediapipe" not in p.parts
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    return next((p for p in cands if p.exists()), None)


@st.cache_resource(show_spinner="Загружаю модель…")
def load_classifier(backend: str, weights: str) -> dict:
    if backend == "yolo":
        from ultralytics import YOLO

        model = YOLO(weights)
        classes = [model.names[i] for i in range(len(model.names))]
        return {"kind": "yolo", "model": model, "classes": classes}

    ckpt = dc.load_checkpoint(weights, DEVICE)
    classes = list(ckpt["classes"])
    img_size = int(ckpt.get("img_size", dc.IMG_SIZE))
    if backend == "vit":
        model = dc.build_vit(
            ckpt.get("backbone", DEFAULT_VIT_BACKBONE),
            num_classes=len(classes),
            pretrained=False,
            img_size=img_size,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()
        return {
            "kind": "vit",
            "model": model,
            "classes": classes,
            "tf": dc.build_eval_transform(img_size),
        }

    model = dc.LandmarkMLP(
        in_dim=int(ckpt.get("in_dim", dc.N_LANDMARK_FEATURES)),
        n_classes=len(classes),
        hidden=tuple(ckpt.get("hidden", (256, 128))),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE).eval()
    return {"kind": "mlp", "model": model, "classes": classes}


@st.cache_resource(show_spinner="Запускаю MediaPipe…")
def load_detector(min_conf: float) -> dc.HandLandmarkDetector:
    return dc.HandLandmarkDetector(
        static_image_mode=False, max_hands=1, min_conf=min_conf, model_complexity=1
    )


def predict(clf: dict, frame_bgr: np.ndarray, lm: np.ndarray, crop_pad: float) -> np.ndarray:
    """Вероятности по всем классам для одной кисти."""
    kind = clf["kind"]
    if kind == "mlp":
        x = torch.from_numpy(dc.landmarks_to_features(lm))[None].to(DEVICE)
        with torch.no_grad():
            return torch.softmax(clf["model"](x), dim=1)[0].cpu().numpy()

    h, w = frame_bgr.shape[:2]
    bbox = dc.landmarks_bbox(lm, w, h, pad=crop_pad)
    crop = dc.crop_square(frame_bgr, bbox, pad=0.0)

    if kind == "yolo":
        res = clf["model"].predict(crop, imgsz=dc.IMG_SIZE, verbose=False)[0]
        return res.probs.data.cpu().numpy()

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = clf["tf"](Image.fromarray(rgb))[None].to(DEVICE)
    with torch.no_grad():
        return torch.softmax(clf["model"](x), dim=1)[0].cpu().numpy()


# ----------------------------------------------------------------------------
# Вспомогательное
# ----------------------------------------------------------------------------
def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    return cap


try:
    _ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _ST_VER = (1, 0)


def show_image(placeholder, rgb: np.ndarray) -> None:
    if _ST_VER >= (1, 50):
        placeholder.image(rgb, channels="RGB", width="stretch")
    else:
        placeholder.image(rgb, channels="RGB", use_container_width=True)


# ----------------------------------------------------------------------------
# Боковая панель
# ----------------------------------------------------------------------------
st.session_state.setdefault("word", "")

with st.sidebar:
    backend = st.radio("Модель", list(BACKENDS), format_func=BACKENDS.get)
    found = find_weights(backend)
    weights = str(found) if found else ""
    camera = st.number_input("Камера", min_value=0, max_value=9, value=0, step=1)

# Остальные параметры зафиксированы
mirror = False          # зеркалирование меняет жесты
max_w = 800             # ширина кадра, px
min_conf = 0.45         # минимальная уверенность
window = 9              # окно сглаживания, кадров
min_votes = 5           # совпадений для фиксации буквы
hold = 0.7              # удержание жеста для записи буквы, с
crop_pad = 0.15         # отступ кропа вокруг кисти (YOLO и ViT)
show_skeleton = True

# ----------------------------------------------------------------------------
# Основной экран
# ----------------------------------------------------------------------------
st.title("Real time")

left, right = st.columns([3, 2])
with left:
    running = st.toggle("Включить камеру", key="running")
    frame_ph = st.empty()
with right:
    st.subheader("Буква")
    letter_ph = st.empty()
    top_ph = st.empty()
    st.subheader("Слово")
    word_ph = st.empty()
    b1, b2, b3 = st.columns(3)
    if b1.button("Пробел"):
        st.session_state.word += " "
    if b2.button("Удалить"):
        st.session_state.word = st.session_state.word[:-1]
    if b3.button("Очистить"):
        st.session_state.word = ""


def render_word() -> None:
    word_ph.markdown(f"### {st.session_state.word or '…'}")


render_word()

if not running:
    frame_ph.info("Включите камеру переключателем сверху.")
    st.stop()

if not weights or not Path(weights).exists():
    st.error(f"Не найден файл весов: «{weights}». Укажите путь в боковой панели "
             "или обучите модель в ноутбуке (папка runs/).")
    st.stop()

try:
    clf = load_classifier(backend, weights)
    detector = load_detector(float(min_conf))
except Exception as exc:  # noqa: BLE001
    st.error(f"Не удалось загрузить модель: {exc}")
    st.stop()

cap = open_camera(int(camera))
if not cap.isOpened():
    cap.release()
    st.error("Не удалось открыть камеру. Закройте другие программы, использующие её, "
             "или укажите другой номер камеры.")
    st.stop()

smoother = dc.PredictionSmoother(window=int(window), min_votes=int(min_votes))
classes = clf["classes"]
hold_letter: str | None = None
hold_t0 = 0.0
locked: str | None = None
fps, t_prev, frame_no = 0.0, time.time(), 0

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            frame_ph.error("Камера не отдаёт кадры.")
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        if frame.shape[1] > max_w:
            scale = max_w / frame.shape[1]
            frame = cv2.resize(frame, (max_w, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)

        h, w = frame.shape[:2]
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3) if fps else 1.0 / max(now - t_prev, 1e-3)
        t_prev = now

        lm = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lines = [(f"FPS {fps:.0f}", (10, h - 32), 20, (255, 255, 255), 1)]
        label, conf, top3 = None, 0.0, []

        if lm is None:
            smoother.reset()
            hold_letter, locked = None, None
        else:
            probs = predict(clf, frame, lm, float(crop_pad))
            idx, conf, stable = smoother.update(probs)
            label = dc.letter_for(classes[idx])
            top3 = [(dc.letter_for(classes[i]), p) for i, p in dc.top_k(probs, 3)]
            accepted = stable and conf >= min_conf

            progress = 0.0
            if accepted:
                if locked is not None and label != locked:
                    locked = None
                if label == locked:
                    progress = 1.0
                elif label != hold_letter:
                    hold_letter, hold_t0 = label, now
                else:
                    progress = min(1.0, (now - hold_t0) / float(hold))
                    if progress >= 1.0:
                        st.session_state.word += label
                        locked = label
                        render_word()
            else:
                hold_letter = None

            if show_skeleton:
                dc.draw_landmarks(frame, lm)
            color = (120, 255, 120) if accepted else (120, 180, 255)
            lines.append((f"{label}  {conf * 100:.0f}%", (10, 6), 46, color, 2))
            bar_w = int((w - 20) * progress)
            cv2.rectangle(frame, (10, 62), (w - 10, 70), (60, 60, 60), -1)
            if bar_w > 0:
                cv2.rectangle(frame, (10, 62), (10 + bar_w, 70), (120, 255, 120), -1)

        frame = dc.put_lines_ru(frame, lines)
        show_image(frame_ph, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        frame_no += 1
        if frame_no % 2 == 0:
            if label is None:
                letter_ph.markdown("## —\nРуки в кадре нет")
            else:
                letter_ph.markdown(f"## {label}")
                top_ph.markdown("\n".join(f"{l}: **{p * 100:.0f}%**" for l, p in top3))
finally:
    cap.release()
