# Қазақ дактилін тану — ноутбук және демо

Жобаның барлық коды **екі файлда**. Сыртқы модуль жоқ: препроцессинг, MediaPipe детекторы,
75 белгі, MLP және ViT функциялары ноутбукта да, демода да өз ішінде.

| Файл | Қызметі |
|---|---|
| `kazakh_dactyl_training.ipynb` | деректер жиыны, бөлу, аугментация, үш модельді оқыту, метрикалар, визуализация, талдау |
| `realtime_demo.py` | веб-камера/видео демосы: ViT, YOLO немесе MediaPipe+MLP, тегістеу, FPS, автотерім |
| `requirements.txt` | тәуелділіктер |
| `runs/` | чекпоинттер, `splits.csv`, есептер (ноутбук жасайды) |
| `models/hand_landmarker.task` | MediaPipe моделі (автоматты жүктеледі) |

Деректер: `C:\Users\Kurmangali\Documents\dataset` — 42 класс, 4287 кадр 224×224.

## Орнату

Python 3.11–3.14 (тексерілген: 3.14 + torch 2.11.0+cu128). RTX 50xx үшін CUDA 12.8 керек.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -U pip wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Оқыту

```powershell
jupyter lab kazakh_dactyl_training.ipynb
```

Ячейкалар ретімен орындалады: деректер → бөлу → аугментация → YOLO → ViT → MediaPipe+MLP →
бағалау → визуализация → талдау. Барлығы шамамен 20–30 минут (RTX 5060).

Нәтижелер `runs/` ішінде:

| Модель | Чекпоинт |
|---|---|
| YOLO11n-cls | `runs/yolo/cls/weights/best.pt` |
| ViT-S/16 | `runs/vit/best.pt` |
| MediaPipe+MLP | `runs/mediapipe/best.pt` |

## Демо

```powershell
python realtime_demo.py --backend vit --weights runs/vit/best.pt
python realtime_demo.py --backend yolo --weights runs/yolo/cls/weights/best.pt
python realtime_demo.py --backend mediapipe --weights runs/mediapipe/best.pt

python realtime_demo.py --backend vit --benchmark 300    # FPS өлшеу
python realtime_demo.py --backend vit --video test.mp4 --save out.mp4
```

Клавиатура: `q` — шығу, `c` — тазалау, `Space` — бос орын, `Backspace` — өшіру, `s` — кадр сақтау.

## Соңғы нәтижелер (642 тест кадры)

| Модель | Accuracy | Precision | Recall | F1 | Латенттілік |
|---|---|---|---|---|---|
| YOLO11n-cls | 99.53 % | 99.55 % | 99.47 % | 99.49 % | 5.62 мс |
| ViT-S/16 | 99.38 % | 99.42 % | 99.34 % | 99.35 % | 5.82 мс |
| MediaPipe+MLP | 93.29 % | 94.01 % | 92.42 % | 92.31 % | 0.53 мс |

Деректер ағуы топтық бөлумен жойылған: тесттің 64 %-ында train-де көшірме болған, қазір 0 %
(sim ≥ 0.97). Егжей-тегжейі ноутбуктың 2-бөлімінде.
