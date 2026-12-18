# 🎭 AI Face Recognition System

Real-time face detection and recognition powered by **OpenCV** and the **LBPH** (Local Binary Patterns Histograms) algorithm.

---

## Features

| Phase | Description | Script |
|-------|-------------|--------|
| **1** | Real-time face detection with Haar Cascade | `main.py → option 1` |
| **2** | Automatic face-image capture for dataset building | `main.py → option 2` or `python -m src.capture_faces` |
| **3** | Train an LBPH face-recognition model | `main.py → option 3` or `python -m src.trainer` |
| **4** | Real-time face identification with name + confidence | `main.py → option 4` or `python -m src.recognizer` |

---

## Project Structure

```
face recognition/
├── dataset/              ← captured face images (auto-created)
│   └── YourName/
├── models/               ← trained model files  (auto-created)
│   ├── face_recognizer.yml
│   └── label_map.json
├── haarcascades/
│   └── haarcascade_frontalface_default.xml
├── src/
│   ├── __init__.py
│   ├── camera.py         ← webcam wrapper
│   ├── detector.py       ← Haar cascade face detector
│   ├── capture_faces.py  ← Phase 2 — dataset collection
│   ├── trainer.py        ← Phase 3 — model training
│   ├── recognizer.py     ← Phase 4 — live recognition
│   └── utils.py          ← shared constants & helpers
├── main.py               ← unified entry point (menu)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install opencv-contrib-python   # needed for LBPH recognizer
```

### 3. Run the app

```bash
python main.py
```

Follow the on-screen menu:

1. **Option 1** — Verify your webcam works and faces are detected.
2. **Option 2** — Enter your name and capture ~400 face images (move your head, vary expressions).
3. **Option 3** — Train the model on the captured images.
4. **Option 4** — See yourself recognized in real time!

---

## Controls

- **ESC** — Exit the current webcam window.
- **Ctrl+C** — Quit the program.

---

## Adding More People

Simply run Option 2 again with a **different name**.  
Then re-train the model with Option 3.

---

## Requirements

- Python 3.10+
- A working webcam
- `opencv-python` ≥ 4.10
- `opencv-contrib-python` (for `cv2.face` module)
- `numpy`

---

## Future Expansion Ideas

- Multiple-person registration through a UI
- Voice announcements of recognized people
- Attendance logging with timestamps
- Emotion / blink / gaze detection
- AI accessibility features for visually impaired users

---

## License

The Haar cascade XML file is provided under the [Intel License for Open Source Computer Vision Library](https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml).
