import ctypes
import math
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pygame
from cvzone.FaceMeshModule import FaceMeshDetector
from ultralytics import YOLO

# ------------------- PATHS & CONSTANTS -------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_NAME = "Smart Study Monitor"

# Facial Landmark Indices (MediaPipe FaceMesh 468-point topology)
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
LEFT_EYE_LEFT, LEFT_EYE_RIGHT = 130, 243
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT = 362, 263
MOUTH_TOP, MOUTH_BOTTOM = 13, 14
MOUTH_LEFT, MOUTH_RIGHT = 78, 308
NOSE_TIP = 1

# Futuristic Face HUD Contour Loops
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_CONTOUR = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [336, 296, 334, 293, 300]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]

# Detection Thresholds
EYE_CLOSED_RATIO = 11.5
SLEEP_THRESHOLD_FRAMES = 15
COVER_THRESHOLD_FRAMES = 20
YAWN_RATIO_THRESHOLD = 48.0
YAWN_THRESHOLD_FRAMES = 12
HEAD_TILT_THRESHOLD_DEG = 16.0
YOLO_INTERVAL_FRAMES = 2
PHONE_CONF_THRESHOLD = 0.48
ALARM_STOP_GRACE_FRAMES = 25   # ~1 sec of clean focus before stopping active voice
ALARM_COOLDOWN_SEC = 1.5

# Pomodoro Defaults (seconds)
POMODORO_FOCUS_SEC = 25 * 60
POMODORO_BREAK_SEC = 5 * 60

# Neon Glass HUD Colors (BGR)
GLASS_BG = (18, 15, 13)
GLASS_BTN_BG = (38, 32, 28)
BORDER_COLOR = (108, 98, 90)
TEXT_PRIMARY = (248, 246, 242)
TEXT_MUTED = (195, 190, 184)
ACCENT_CYAN = (235, 215, 80)
ACCENT_GREEN = (125, 230, 115)
ACCENT_BLUE = (245, 180, 70)
ACCENT_ORANGE = (60, 165, 255)
ACCENT_RED = (80, 75, 250)


def get_screen_resolution():
    """Return primary monitor (width, height) with safe fallback."""
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        if w >= 800 and h >= 600:
            return w, h
    except Exception:
        pass
    return 1920, 1080


def load_audio():
    """Initialize pygame mixer and load all available voice/alarm tracks."""
    sounds = {
        "sleep": None,
        "facehide": None,
        "phone": None,
        "yawn": None,
        "break": None,
    }
    mapping = {
        "yawn": "1.mp3",
        "break": "2.mp3",
        "sleep": "3.mp3",
        "phone": "4.mp3",
        "facehide": "5.mp3",
    }
    try:
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
        for key, filename in mapping.items():
            path = os.path.join(BASE_DIR, filename)
            if os.path.exists(path):
                sounds[key] = pygame.mixer.Sound(path)
            elif key in ("yawn", "break", "sleep"):
                print(f"Warning: Audio file not found: {path}")
    except Exception as exc:
        print(f"Warning: Audio initialization failed ({exc}). Running in visual-only mode.")
    return sounds


def get_working_camera():
    """Probe camera indices 0..3 and return an active VideoCapture."""
    for index in (0, 1, 2, 3):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"Connected to camera at index {index}")
                return cap
            cap.release()
    print("Warning: No active camera stream found, defaulting to index 0")
    return cv2.VideoCapture(0)


def format_duration(seconds):
    """Format seconds as MM:SS or HH:MM:SS."""
    seconds = max(0, int(seconds))
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def cover_frame_to_screen(frame, target_w, target_h):
    """Scale and center-crop frame to fill target_w x target_h with zero black bars."""
    fh, fw = frame.shape[:2]
    scale = max(target_w / fw, target_h / fh)
    new_w, new_h = max(target_w, int(fw * scale)), max(target_h, int(fh * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x_off = (new_w - target_w) // 2
    y_off = (new_h - target_h) // 2
    return resized[y_off : y_off + target_h, x_off : x_off + target_w].copy()


def draw_rounded_rect(canvas, pt1, pt2, color, radius=12, thickness=-1):
    """Draw a rounded rectangle on canvas."""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(canvas, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(canvas, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in (
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius),
        ):
            cv2.circle(canvas, (cx, cy), radius, color, -1, cv2.LINE_AA)
    else:
        cv2.line(canvas, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(canvas, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_glass_panel(canvas, x1, y1, x2, y2, alpha=0.52, fill_color=GLASS_BG, border_color=BORDER_COLOR, radius=14, title=None, accent=None):
    """Draw a fast ROI-blended semi-transparent glassmorphic panel."""
    ch, cw = canvas.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(cw, x2), min(ch, y2)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return

    roi = canvas[y1:y2, x1:x2]
    overlay = roi.copy()
    draw_rounded_rect(overlay, (0, 0), (x2 - x1 - 1, y2 - y1 - 1), fill_color, radius=radius, thickness=-1)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    draw_rounded_rect(canvas, (x1, y1), (x2 - 1, y2 - 1), border_color, radius=radius, thickness=1)

    if accent is not None:
        cv2.line(canvas, (x1 + 2, y1 + 14), (x1 + 2, y2 - 14), accent, 3, cv2.LINE_AA)

    if title:
        cv2.putText(canvas, title, (x1 + 16, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)


def draw_progress_bar(canvas, x, y, w, h, progress, fill_color, bg_color=(28, 24, 22)):
    """Draw a sleek rounded progress bar."""
    progress = max(0.0, min(1.0, progress))
    r = max(2, h // 2)
    draw_rounded_rect(canvas, (x, y), (x + w, y + h), bg_color, radius=r, thickness=-1)
    fill_w = int(w * progress)
    if fill_w >= h:
        draw_rounded_rect(canvas, (x, y), (x + fill_w, y + h), fill_color, radius=r, thickness=-1)
    elif fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), fill_color, -1)


def draw_sparkline(canvas, x, y, w, h, values, color):
    """Draw a sleek mini focus trend line chart."""
    draw_rounded_rect(canvas, (x, y), (x + w, y + h), (22, 18, 16), radius=6, thickness=-1)
    if len(values) < 2:
        return
    pts = []
    n = len(values)
    for idx, val in enumerate(values):
        px = x + 4 + int((w - 8) * (idx / max(1, n - 1)))
        py = y + h - 4 - int((h - 8) * max(0.0, min(1.0, val / 100.0)))
        pts.append([px, py])
    pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [pts_arr], False, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, tuple(pts[-1]), 3, TEXT_PRIMARY, -1, cv2.LINE_AA)


def draw_corner_brackets(img, x1, y1, x2, y2, color, length=20, thickness=2):
    """Draw futuristic targeting corner brackets around a bounding box."""
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def draw_face_hud(img, face, eye_color, mouth_color, hud_color, eye_ratio, mouth_ratio, tilt_deg, status_tag="FACE LOCKED"):
    """Draw Jarvis-style biometric face mesh, eye reticles, scanline, and callouts."""
    pts = np.array(face, dtype=np.int32)
    fh, fw = img.shape[:2]

    # 1. Translucent facial geometry wireframe (oval, brows, nose bridge, cheekbones)
    overlay = img.copy()
    cv2.polylines(overlay, [pts[FACE_OVAL_IDX].reshape((-1, 1, 2))], True, hud_color, 1, cv2.LINE_AA)
    cv2.polylines(overlay, [pts[LEFT_BROW].reshape((-1, 1, 2))], False, hud_color, 1, cv2.LINE_AA)
    cv2.polylines(overlay, [pts[RIGHT_BROW].reshape((-1, 1, 2))], False, hud_color, 1, cv2.LINE_AA)
    cv2.polylines(overlay, [pts[NOSE_BRIDGE].reshape((-1, 1, 2))], False, ACCENT_CYAN, 1, cv2.LINE_AA)
    cv2.line(overlay, tuple(face[234]), tuple(face[NOSE_TIP]), ACCENT_CYAN, 1, cv2.LINE_AA)
    cv2.line(overlay, tuple(face[454]), tuple(face[NOSE_TIP]), ACCENT_CYAN, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.32, img, 0.68, 0, img)

    # 2. Crisp Eye & Mouth Contours + Eye Reticles
    cv2.polylines(img, [pts[LEFT_EYE_CONTOUR].reshape((-1, 1, 2))], True, eye_color, 1, cv2.LINE_AA)
    cv2.polylines(img, [pts[RIGHT_EYE_CONTOUR].reshape((-1, 1, 2))], True, eye_color, 1, cv2.LINE_AA)
    cv2.polylines(img, [pts[LIPS_CONTOUR].reshape((-1, 1, 2))], True, mouth_color, 1, cv2.LINE_AA)

    for top_i, bot_i, left_i, right_i in (
        (LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_LEFT, LEFT_EYE_RIGHT),
        (RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT),
    ):
        cx = (face[left_i][0] + face[right_i][0]) // 2
        cy = (face[top_i][1] + face[bot_i][1]) // 2
        cv2.circle(img, (cx, cy), 4, eye_color, 1, cv2.LINE_AA)
        cv2.line(img, (cx - 7, cy), (cx + 7, cy), eye_color, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - 7), (cx, cy + 7), eye_color, 1, cv2.LINE_AA)

    # 3. Sci-Fi Corner Targeting Brackets & Animated Scan Beam
    min_x = max(8, int(pts[:, 0].min()) - 20)
    min_y = max(8, int(pts[:, 1].min()) - 24)
    max_x = min(fw - 8, int(pts[:, 0].max()) + 20)
    max_y = min(fh - 8, int(pts[:, 1].max()) + 16)
    draw_corner_brackets(img, min_x, min_y, max_x, max_y, hud_color, length=18, thickness=2)

    # Smooth animated scanline sweeping up & down
    scan_phase = (math.sin(time.time() * 2.4) + 1.0) * 0.5
    scan_y = int(min_y + 6 + scan_phase * max(1, (max_y - min_y - 12)))
    scan_overlay = img.copy()
    cv2.line(scan_overlay, (min_x + 4, scan_y), (max_x - 4, scan_y), hud_color, 1, cv2.LINE_AA)
    cv2.addWeighted(scan_overlay, 0.45, img, 0.55, 0, img)

    # 4. Header Tag & Biometric Leader Callout
    posture_txt = "TILT" if abs(tilt_deg) > HEAD_TILT_THRESHOLD_DEG else "OK"
    cv2.putText(img, f"{status_tag} | POSTURE {posture_txt}", (min_x + 4, max(16, min_y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, hud_color, 1, cv2.LINE_AA)

    if max_x + 95 < fw:
        ex, ey = face[RIGHT_EYE_RIGHT]
        cv2.line(img, (ex, ey), (max_x + 12, ey - 10), eye_color, 1, cv2.LINE_AA)
        cv2.putText(img, f"EYE {eye_ratio:.0f}", (max_x + 15, ey - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, eye_color, 1, cv2.LINE_AA)
        mx, my = face[MOUTH_RIGHT]
        cv2.line(img, (mx, my), (max_x + 12, my + 8), mouth_color, 1, cv2.LINE_AA)
        cv2.putText(img, f"YWN {mouth_ratio:.0f}", (max_x + 15, my + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, mouth_color, 1, cv2.LINE_AA)


def print_session_summary(stats):
    """Print terminal summary without writing any personal data to disk."""
    total_tracked = stats["focused_sec"] + stats["distracted_sec"]
    focus_pct = (stats["focused_sec"] / total_tracked * 100.0) if total_tracked > 0 else 0.0

    print("\n--- Study Session Summary ---")
    print(f"Focused Time   : {format_duration(stats['focused_sec'])}")
    print(f"Distracted Time: {format_duration(stats['distracted_sec'])}")
    print(f"Focus Score    : {focus_pct:.1f}%")
    print(
        f"Alerts         : Sleep={stats['sleep_count']}, "
        f"Phone={stats['phone_count']}, Face={stats['facehide_count']}, Yawns={stats['yawn_count']}"
    )


def main():
    screen_w, screen_h = get_screen_resolution()
    sounds = load_audio()
    cap = get_working_camera()
    face_detector = FaceMeshDetector(maxFaces=1)
    phone_detector = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    class_names = phone_detector.names

    # Fullscreen Window Setup
    is_fullscreen = True
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Detection & Audio State
    closed_frames = 0
    covered_frames = 0
    yawn_frames = 0
    yawn_active = False
    clean_frames = 0
    frame_idx = 0
    cached_phone_boxes = []
    current_playing = None
    active_alert_type = None
    last_alarm_end_time = 0.0
    volume = 0.85

    # Study, Streak & Pomodoro State
    is_paused = False
    is_muted = False
    is_break_mode = False
    pomodoro_cycle = 1
    pomodoro_remaining = float(POMODORO_FOCUS_SEC)
    last_tick = time.time()
    last_spark_sample = time.time()
    focus_history = deque([100.0], maxlen=40)
    current_streak_sec = 0.0
    best_streak_sec = 0.0
    fps = 0.0
    pending_action = None
    button_rects = []

    stats = {
        "focused_sec": 0.0,
        "distracted_sec": 0.0,
        "sleep_count": 0,
        "phone_count": 0,
        "facehide_count": 0,
        "yawn_count": 0,
    }

    def on_mouse(event, mx, my, _flags, _param):
        nonlocal pending_action
        if event == cv2.EVENT_LBUTTONDOWN:
            for x1, y1, x2, y2, action in button_rects:
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    pending_action = action
                    break

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    def stop_audio():
        nonlocal current_playing, last_alarm_end_time
        try:
            if pygame.mixer.get_init() and pygame.mixer.get_busy():
                pygame.mixer.stop()
                last_alarm_end_time = time.time()
        except Exception:
            pass
        current_playing = None

    def play_alarm(kind, ignore_cooldown=False):
        nonlocal current_playing
        sound = sounds.get(kind)
        if is_muted or sound is None:
            return
        if not ignore_cooldown and (time.time() - last_alarm_end_time) < ALARM_COOLDOWN_SEC:
            return
        try:
            if not pygame.mixer.get_busy():
                sound.set_volume(volume)
                sound.play(0)
                current_playing = kind
        except Exception:
            pass

    def handle_action(action):
        nonlocal is_fullscreen, is_muted, is_paused, is_break_mode, pomodoro_remaining, stats, volume, current_streak_sec
        if action == "quit":
            return True
        if action == "fullscreen":
            is_fullscreen = not is_fullscreen
            mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
        elif action == "mute":
            is_muted = not is_muted
            if is_muted:
                stop_audio()
        elif action == "pause":
            is_paused = not is_paused
            if is_paused:
                stop_audio()
        elif action == "break":
            is_break_mode = not is_break_mode
            pomodoro_remaining = float(POMODORO_BREAK_SEC if is_break_mode else POMODORO_FOCUS_SEC)
            stop_audio()
            play_alarm("break", ignore_cooldown=True)
        elif action == "reset":
            stats = {k: 0.0 if "sec" in k else 0 for k in stats}
            current_streak_sec = 0.0
            focus_history.clear()
            focus_history.append(100.0)
            pomodoro_remaining = float(POMODORO_BREAK_SEC if is_break_mode else POMODORO_FOCUS_SEC)
            stop_audio()
        elif action == "vol_up":
            volume = min(1.0, round(volume + 0.1, 2))
            is_muted = False
        elif action == "vol_down":
            volume = max(0.0, round(volume - 0.1, 2))
            if volume == 0.0:
                is_muted = True
                stop_audio()
        return False

    while True:
        now = time.time()
        dt = min(now - last_tick, 0.5)
        last_tick = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        try:
            success, img = cap.read()
        except cv2.error:
            success, img = False, None
        if not success or img is None:
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            continue

        img = cv2.flip(img, 1)  # Natural mirror view
        frame_idx += 1

        try:
            is_audio_busy = bool(pygame.mixer.get_init() and pygame.mixer.get_busy())
        except Exception:
            is_audio_busy = False
        if not is_audio_busy and current_playing is not None:
            current_playing = None
            last_alarm_end_time = time.time()

        # ------------------- 1. FACE, SLEEP, YAWN & POSTURE DETECTION -------------------
        is_sleepy = False
        is_face_covered = False
        is_yawning = False
        eye_ratio = 0.0
        mouth_ratio = 0.0
        tilt_deg = 0.0

        if not is_paused and not is_break_mode:
            img, faces = face_detector.findFaceMesh(img, draw=False)
            if faces:
                covered_frames = 0
                face = faces[0]

                le_v, _ = face_detector.findDistance(face[LEFT_EYE_TOP], face[LEFT_EYE_BOTTOM])
                le_h, _ = face_detector.findDistance(face[LEFT_EYE_LEFT], face[LEFT_EYE_RIGHT])
                re_v, _ = face_detector.findDistance(face[RIGHT_EYE_TOP], face[RIGHT_EYE_BOTTOM])
                re_h, _ = face_detector.findDistance(face[RIGHT_EYE_LEFT], face[RIGHT_EYE_RIGHT])

                left_ratio = (le_v / max(le_h, 1.0)) * 100.0
                right_ratio = (re_v / max(re_h, 1.0)) * 100.0
                eye_ratio = (left_ratio + right_ratio) / 2.0

                if eye_ratio < EYE_CLOSED_RATIO:
                    closed_frames += 1
                else:
                    closed_frames = 0

                if closed_frames >= SLEEP_THRESHOLD_FRAMES:
                    is_sleepy = True

                m_v, _ = face_detector.findDistance(face[MOUTH_TOP], face[MOUTH_BOTTOM])
                m_h, _ = face_detector.findDistance(face[MOUTH_LEFT], face[MOUTH_RIGHT])
                mouth_ratio = (m_v / max(m_h, 1.0)) * 100.0

                if mouth_ratio > YAWN_RATIO_THRESHOLD:
                    yawn_frames += 1
                else:
                    yawn_frames = 0
                    yawn_active = False

                if yawn_frames >= YAWN_THRESHOLD_FRAMES:
                    is_yawning = True
                    if not yawn_active:
                        stats["yawn_count"] += 1
                        yawn_active = True

                # Head tilt angle from outer eye corners
                dx = face[RIGHT_EYE_RIGHT][0] - face[LEFT_EYE_LEFT][0]
                dy = face[RIGHT_EYE_RIGHT][1] - face[LEFT_EYE_LEFT][1]
                tilt_deg = math.degrees(math.atan2(dy, max(abs(dx), 1)))

                eye_col = ACCENT_RED if eye_ratio < EYE_CLOSED_RATIO else ACCENT_CYAN
                mouth_col = ACCENT_BLUE if mouth_ratio > YAWN_RATIO_THRESHOLD else ACCENT_CYAN
                hud_col = ACCENT_RED if is_sleepy else (ACCENT_BLUE if is_yawning else ACCENT_GREEN)
                tag = "DROWSY!" if is_sleepy else ("YAWNING" if is_yawning else "FACE LOCKED")
                draw_face_hud(img, face, eye_col, mouth_col, hud_col, eye_ratio, mouth_ratio, tilt_deg, status_tag=tag)
            else:
                closed_frames = 0
                yawn_frames = 0
                yawn_active = False
                covered_frames += 1
                if covered_frames >= COVER_THRESHOLD_FRAMES:
                    is_face_covered = True

            # ------------------- 2. PHONE DETECTION (STRIDED FOR HIGH FPS) -------------------
            if frame_idx % YOLO_INTERVAL_FRAMES == 1:
                results = phone_detector.predict(img, imgsz=416, stream=True, verbose=False)
                new_boxes = []
                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        if class_names[cls_id] == "cell phone" and conf >= PHONE_CONF_THRESHOLD:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            new_boxes.append((x1, y1, x2, y2, conf))
                cached_phone_boxes = new_boxes

            phone_detected = len(cached_phone_boxes) > 0
            for x1, y1, x2, y2, conf in cached_phone_boxes:
                draw_corner_brackets(img, x1, y1, x2, y2, ACCENT_ORANGE, length=16, thickness=2)
                cv2.putText(img, f"PHONE {int(conf * 100)}%", (x1 + 2, max(y1 - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ACCENT_ORANGE, 2, cv2.LINE_AA)
        else:
            phone_detected = False
            cached_phone_boxes = []

        # ------------------- 3. PRIORITY ALERT & STUDY TIMER LOGIC -------------------
        new_alert = None
        banner_title = None
        banner_sub = None
        banner_color = ACCENT_GREEN

        if is_face_covered:
            new_alert = "facehide"
            banner_title = "FACE NOT VISIBLE"
            banner_sub = "Uncover your face and stay in frame"
            banner_color = ACCENT_RED
        elif is_sleepy:
            new_alert = "sleep"
            banner_title = "WAKE UP & FOCUS!"
            banner_sub = "Drowsiness detected — sit up straight"
            banner_color = ACCENT_RED
        elif phone_detected:
            new_alert = "phone"
            banner_title = "PUT THE PHONE AWAY!"
            banner_sub = "Phone distraction detected"
            banner_color = ACCENT_ORANGE
        elif is_yawning:
            banner_title = "YAWN DETECTED"
            banner_sub = "Take a deep breath or drink some water"
            banner_color = ACCENT_BLUE
            if sounds.get("yawn") is not None:
                play_alarm("yawn")

        if new_alert is not None:
            clean_frames = 0
            if active_alert_type != new_alert:
                if new_alert == "facehide":
                    stats["facehide_count"] += 1
                elif new_alert == "sleep":
                    stats["sleep_count"] += 1
                elif new_alert == "phone":
                    stats["phone_count"] += 1
                active_alert_type = new_alert
            play_alarm(new_alert)
        else:
            active_alert_type = None
            clean_frames += 1
            if clean_frames >= ALARM_STOP_GRACE_FRAMES and current_playing not in (None, "yawn", "break"):
                stop_audio()

        if not is_paused:
            pomodoro_remaining -= dt
            if pomodoro_remaining <= 0:
                if is_break_mode:
                    pomodoro_cycle += 1
                is_break_mode = not is_break_mode
                pomodoro_remaining = float(POMODORO_BREAK_SEC if is_break_mode else POMODORO_FOCUS_SEC)
                stop_audio()
                play_alarm("break", ignore_cooldown=True)

            if not is_break_mode:
                if new_alert is not None:
                    stats["distracted_sec"] += dt
                    current_streak_sec = 0.0
                else:
                    stats["focused_sec"] += dt
                    current_streak_sec += dt
                    best_streak_sec = max(best_streak_sec, current_streak_sec)

        total_tracked = stats["focused_sec"] + stats["distracted_sec"]
        focus_pct = (stats["focused_sec"] / total_tracked * 100.0) if total_tracked > 0 else 100.0
        if now - last_spark_sample >= 3.0 and not is_paused:
            focus_history.append(focus_pct)
            last_spark_sample = now

        # ------------------- 4. FULL-BLEED CAMERA + TRANSPARENT GLASS HUD -------------------
        canvas = cover_frame_to_screen(img, screen_w, screen_h)
        margin = 18

        # Pulsing Screen Edge Glow when distracted
        if new_alert is not None:
            pulse = 2 + int(3 * (0.5 + 0.5 * math.sin(now * 6.0)))
            cv2.rectangle(canvas, (0, 0), (screen_w - 1, screen_h - 1), banner_color, pulse)

        # Top Floating Glass Bar
        top_h = 56
        draw_glass_panel(canvas, margin, margin, screen_w - margin, margin + top_h, alpha=0.52, radius=14)
        rec_on = (int(now * 2) % 2 == 0) and not is_paused
        cv2.circle(canvas, (margin + 24, margin + 28), 5, ACCENT_RED if rec_on else TEXT_MUTED, -1, cv2.LINE_AA)
        cv2.putText(canvas, "SMART STUDY MONITOR", (margin + 38, margin + 35), cv2.FONT_HERSHEY_DUPLEX, 0.76, TEXT_PRIMARY, 1, cv2.LINE_AA)

        if is_paused:
            status_label, status_color = "PAUSED", TEXT_MUTED
        elif is_break_mode:
            status_label, status_color = "BREAK TIME", ACCENT_BLUE
        elif new_alert is not None:
            status_label, status_color = "DISTRACTED", ACCENT_RED
        else:
            status_label, status_color = "FOCUSED", ACCENT_GREEN

        draw_rounded_rect(canvas, (margin + 365, margin + 12), (margin + 510, margin + 44), status_color, radius=16, thickness=-1)
        cv2.putText(canvas, status_label, (margin + 382, margin + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (15, 15, 15), 2, cv2.LINE_AA)

        xp_pts = int(stats["focused_sec"] // 5)
        vol_text = "MUTED" if is_muted else f"VOL {int(volume * 100)}%"
        vol_color = ACCENT_RED if is_muted else ACCENT_GREEN
        clock_str = datetime.now().strftime("%I:%M:%S %p")
        cv2.putText(canvas, f"XP {xp_pts}", (screen_w - margin - 495, margin + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ACCENT_CYAN, 2, cv2.LINE_AA)
        cv2.putText(canvas, vol_text, (screen_w - margin - 380, margin + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, vol_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"FPS {int(fps)}", (screen_w - margin - 245, margin + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, clock_str, (screen_w - margin - 140, margin + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_PRIMARY, 1, cv2.LINE_AA)

        # Floating Glass Alert Banner (Top-Center below header)
        active_title, active_sub, active_col = banner_title, banner_sub, banner_color
        if not active_title and is_paused:
            active_title, active_sub, active_col = "MONITORING PAUSED", "Press [P] or click Resume to continue", TEXT_MUTED
        elif not active_title and is_break_mode:
            active_title, active_sub, active_col = "BREAK TIME", f"Relax! Focus resumes in {format_duration(pomodoro_remaining)}", ACCENT_BLUE

        if active_title:
            bw = min(520, screen_w - 420)
            bx1 = (screen_w - bw) // 2
            by1 = margin + top_h + 14
            draw_glass_panel(canvas, bx1, by1, bx1 + bw, by1 + 64, alpha=0.68, border_color=active_col, radius=14, accent=active_col)
            cv2.putText(canvas, active_title, (bx1 + 22, by1 + 29), cv2.FONT_HERSHEY_DUPLEX, 0.68, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(canvas, active_sub, (bx1 + 22, by1 + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.46, active_col, 1, cv2.LINE_AA)

        # Right Floating Glass Sidebar
        sb_w = max(310, min(380, int(screen_w * 0.21)))
        sb_x = screen_w - sb_w - margin
        sb_top = margin + top_h + 14
        sb_bottom = screen_h - margin - 68
        gap = 10
        weights = [0.33, 0.18, 0.25, 0.24]
        usable_h = (sb_bottom - sb_top) - gap * (len(weights) - 1)
        heights = [int(usable_h * w) for w in weights]
        heights[-1] = usable_h - sum(heights[:-1])

        # Card 1: Session Analytics + Sparkline + Streak
        y0, h0 = sb_top, heights[0]
        draw_glass_panel(canvas, sb_x, y0, sb_x + sb_w, y0 + h0, alpha=0.52, title="SESSION ANALYTICS", accent=ACCENT_GREEN)
        cv2.putText(canvas, f"{focus_pct:.0f}%", (sb_x + 16, y0 + int(h0 * 0.36)), cv2.FONT_HERSHEY_DUPLEX, 1.05, ACCENT_GREEN, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Streak {format_duration(current_streak_sec)}", (sb_x + 115, y0 + int(h0 * 0.34)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ACCENT_CYAN, 1, cv2.LINE_AA)
        draw_progress_bar(canvas, sb_x + 16, y0 + int(h0 * 0.43), sb_w - 32, 8, focus_pct / 100.0, ACCENT_GREEN)
        draw_sparkline(canvas, sb_x + 16, y0 + int(h0 * 0.51), sb_w - 32, max(24, int(h0 * 0.22)), list(focus_history), ACCENT_GREEN)
        cv2.putText(canvas, f"Focused: {format_duration(stats['focused_sec'])}", (sb_x + 16, y0 + int(h0 * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Distracted: {format_duration(stats['distracted_sec'])}", (sb_x + 16, y0 + int(h0 * 0.94)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ACCENT_ORANGE, 1, cv2.LINE_AA)

        # Card 2: Pomodoro Timer
        y1, h1 = y0 + h0 + gap, heights[1]
        pomo_mode = "BREAK" if is_break_mode else f"FOCUS #{pomodoro_cycle}"
        pomo_total = POMODORO_BREAK_SEC if is_break_mode else POMODORO_FOCUS_SEC
        pomo_color = ACCENT_BLUE if is_break_mode else ACCENT_GREEN
        draw_glass_panel(canvas, sb_x, y1, sb_x + sb_w, y1 + h1, alpha=0.52, title="POMODORO TIMER", accent=pomo_color)
        cv2.putText(canvas, f"{format_duration(pomodoro_remaining)} ({pomo_mode})", (sb_x + 16, y1 + int(h1 * 0.60)), cv2.FONT_HERSHEY_DUPLEX, 0.72, pomo_color, 1, cv2.LINE_AA)
        draw_progress_bar(canvas, sb_x + 16, y1 + int(h1 * 0.78), sb_w - 32, 8, 1.0 - (pomodoro_remaining / pomo_total), pomo_color)

        # Card 3: Live Biometrics
        y2, h2 = y1 + h1 + gap, heights[2]
        draw_glass_panel(canvas, sb_x, y2, sb_x + sb_w, y2 + h2, alpha=0.52, title="LIVE BIOMETRICS", accent=ACCENT_CYAN)
        eye_color = ACCENT_RED if 0 < eye_ratio < EYE_CLOSED_RATIO else ACCENT_CYAN
        cv2.putText(canvas, f"Eye Openness: {eye_ratio:.1f}", (sb_x + 16, y2 + int(h2 * 0.45)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_PRIMARY, 1, cv2.LINE_AA)
        draw_progress_bar(canvas, sb_x + 16, y2 + int(h2 * 0.53), sb_w - 32, 8, min(eye_ratio / 35.0, 1.0), eye_color)
        mouth_color = ACCENT_BLUE if mouth_ratio > YAWN_RATIO_THRESHOLD else ACCENT_CYAN
        cv2.putText(canvas, f"Yawn Index: {mouth_ratio:.1f}", (sb_x + 16, y2 + int(h2 * 0.77)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_PRIMARY, 1, cv2.LINE_AA)
        draw_progress_bar(canvas, sb_x + 16, y2 + int(h2 * 0.85), sb_w - 32, 8, min(mouth_ratio / 80.0, 1.0), mouth_color)

        # Card 4: Distraction Log
        y3, h3 = y2 + h2 + gap, heights[3]
        draw_glass_panel(canvas, sb_x, y3, sb_x + sb_w, y3 + h3, alpha=0.52, title="DISTRACTION LOG", accent=ACCENT_ORANGE)
        col1_x = sb_x + 16
        col2_x = sb_x + sb_w // 2 + 6
        row1_y = y3 + int(h3 * 0.54)
        row2_y = y3 + int(h3 * 0.82)
        cv2.putText(canvas, f"Sleep: {stats['sleep_count']}", (col1_x, row1_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Phone: {stats['phone_count']}", (col2_x, row1_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Face : {stats['facehide_count']}", (col1_x, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Yawns: {stats['yawn_count']}", (col2_x, row2_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)

        # Bottom Floating Glass Control Bar
        bar_h = 52
        bar_y1 = screen_h - margin - bar_h
        draw_glass_panel(canvas, margin, bar_y1, screen_w - margin, screen_h - margin, alpha=0.55, radius=14)
        button_rects = []
        btn_specs = [
            ("[M] Mute" if not is_muted else "[M] Unmute", "mute", ACCENT_RED if is_muted else GLASS_BTN_BG),
            ("[P] Pause" if not is_paused else "[P] Resume", "pause", ACCENT_BLUE if is_paused else GLASS_BTN_BG),
            ("[B] Break" if not is_break_mode else "[B] Focus", "break", ACCENT_BLUE if is_break_mode else GLASS_BTN_BG),
            ("[F] Window" if is_fullscreen else "[F] Fullscreen", "fullscreen", GLASS_BTN_BG),
            ("[R] Reset", "reset", GLASS_BTN_BG),
            ("[Q] Quit", "quit", (60, 48, 105)),
        ]
        btn_gap = 12
        total_btn_area = (screen_w - margin * 2) - 24
        btn_w = (total_btn_area - btn_gap * (len(btn_specs) - 1)) // len(btn_specs)
        for idx, (label, action, bg) in enumerate(btn_specs):
            bx1 = margin + 12 + idx * (btn_w + btn_gap)
            by1 = bar_y1 + 9
            bx2 = bx1 + btn_w
            by2 = bar_y1 + bar_h - 9
            draw_rounded_rect(canvas, (bx1, by1), (bx2, by2), bg, radius=10, thickness=-1)
            draw_rounded_rect(canvas, (bx1, by1), (bx2, by2), BORDER_COLOR, radius=10, thickness=1)
            txt_col = (15, 15, 15) if bg in (ACCENT_RED, ACCENT_BLUE) else TEXT_PRIMARY
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tx = bx1 + max(8, (btn_w - tw) // 2)
            cv2.putText(canvas, label, (tx, by1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)
            button_rects.append((bx1, by1, bx2, by2, action))

        cv2.imshow(WINDOW_NAME, canvas)

        # Handle Window Close, Mouse Click & Keyboard Shortcuts
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        if pending_action is not None:
            act = pending_action
            pending_action = None
            if handle_action(act):
                break

        key = cv2.waitKey(1) & 0xFF
        key_map = {
            ord("q"): "quit",
            27: "quit",
            ord("f"): "fullscreen",
            ord("m"): "mute",
            ord("p"): "pause",
            ord("b"): "break",
            ord("r"): "reset",
            ord("+"): "vol_up",
            ord("="): "vol_up",
            ord("-"): "vol_down",
        }
        if key in key_map and handle_action(key_map[key]):
            break

    stop_audio()
    print_session_summary(stats)
    cap.release()
    try:
        if pygame.mixer.get_init():
            pygame.mixer.quit()
    except Exception:
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

#by Dibyendu pradhan
# https://dibyendup.netlify.app
