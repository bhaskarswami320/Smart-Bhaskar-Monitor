# Smart Study Monitor

Smart Study Monitor is a real-time, webcam-based study companion that helps you stay focused. It detects common distractions such as phone usage, drowsiness, yawning, and a missing face, then shows on-screen alerts and can play audio reminders.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Object%20Detection-00FFFF)

## Features

- **Phone detection** — detects a mobile phone in the camera frame using YOLOv8.
- **Drowsiness detection** — tracks eye openness to identify prolonged eye closure.
- **Yawn detection** — estimates mouth openness to detect yawning.
- **Face visibility monitoring** — alerts when the face is no longer visible for a short period.
- **Posture indicator** — estimates head tilt from facial landmarks.
- **Pomodoro timer** — includes a 25-minute focus session and a 5-minute break cycle.
- **Focus analytics** — shows focused time, distracted time, focus score, focus streak, and a live trend graph.
- **Audio alerts** — supports reminder sounds for selected events.
- **Interactive interface** — fullscreen HUD with mouse controls and keyboard shortcuts.

## Preview

> Add a screenshot or a short demo GIF here after uploading the project to make the repository easier to understand.

## Requirements

- Python 3.9 or later
- A working webcam
- Windows is recommended for the current fullscreen behaviour

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/YOUR-USERNAME/Smart_Study_Monitor.git
   cd Smart_Study_Monitor
   ```

2. Create and activate a virtual environment (recommended).

   **Windows (PowerShell):**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies.

   ```bash
   pip install opencv-python numpy pygame cvzone ultralytics mediapipe
   ```

4. Confirm that these project files are present in the same folder as `app.py`:

   ```text
   yolov8n.pt
   1.mp3
   2.mp3
   3.mp3
   ```

## Run the Project

```bash
python app.py
```

When prompted by your operating system, allow camera access. The app opens in fullscreen mode and starts monitoring the webcam feed.

## Controls

| Key | Action |
| --- | --- |
| `M` | Mute or unmute alerts |
| `P` | Pause or resume monitoring |
| `B` | Switch between focus and break mode |
| `F` | Toggle fullscreen/windowed mode |
| `R` | Reset current session statistics |
| `+` / `=` | Increase alert volume |
| `-` | Decrease alert volume |
| `Q` / `Esc` | Quit the application |

You can also use the on-screen buttons with the mouse.

## Project Structure

```text
Smart_Study_Monitor/
├── app.py                 # Main application
├── yolov8n.pt             # YOLOv8 model used for phone detection
├── 1.mp3                  # Yawn alert audio
├── 2.mp3                  # Break alert audio
├── 3.mp3                  # Drowsiness alert audio
├── face_landmarker.task   # Facial-landmark model asset
├── hand_landmarker.task   # Hand-landmark model asset
└── .gitattributes
```

## How It Works

The application reads frames from the webcam using OpenCV. Facial landmarks from `cvzone`/MediaPipe are used to estimate eye openness, mouth openness, face visibility, and head tilt. YOLOv8 runs periodically on the frame to detect a cell phone. Based on these signals, the app updates the focus dashboard and plays an alert where an audio file is available.

## Troubleshooting

### Camera is not opening

- Close other apps that may be using the webcam, such as Zoom, Teams, or a browser tab.
- Check that camera permission is enabled for Python in Windows privacy settings.
- Reconnect the webcam and run the application again.

### `ModuleNotFoundError`

Activate the virtual environment and reinstall the dependencies:

```bash
pip install opencv-python numpy pygame cvzone ultralytics mediapipe
```

### YOLO model error

Make sure `yolov8n.pt` is in the same directory as `app.py`.

### No sound

Make sure the `.mp3` files are present, your device volume is on, and the app is not muted with the `M` key.

## Privacy

The application processes the live webcam stream locally for monitoring. It does not save webcam video or session data to disk by default.

## Future Improvements

- Add a settings screen for threshold and timer customization.
- Save focus-session reports to CSV or PDF.
- Add a calibration mode for different faces and lighting conditions.
- Package the project as a desktop executable.
- Add unit tests and a `requirements.txt` file.

## Author

**Dibyendu Pradhan**  
Website: [dibyendup.netlify.app](https://dibyendup.netlify.app)

## License

This project currently has no license file. Add an open-source license, such as MIT, before accepting outside contributions or redistribution.
