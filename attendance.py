import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime
from statistics import median

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# FAST, LOW-LAG CAMERA & ATTENDANCE SETTINGS
# ==========================================
LAPTOP_CAM_SOURCE = 0
PHONE_CAM_SOURCE = 1  # Change to 2 or a stream URL if needed

CAMERAS = [
    {
        "key": "in_class",
        "window_title": "In Class - Laptop Cam",
        "role_label": "IN CLASS",
        "source": LAPTOP_CAM_SOURCE,
        "width": 640,
        "height": 480,
        "win_x": 0,
        "win_y": 40,
        "box_color": (0, 255, 0),
        "recognize_faces": True,
    },
    {
        "key": "in_out_breaks",
        "window_title": "In / Out & Breaks - Phone Cam",
        "role_label": "IN / OUT & BREAKS",
        "source": PHONE_CAM_SOURCE,
        "width": 640,
        "height": 480,
        "win_x": 660,
        "win_y": 40,
        "box_color": (0, 200, 255),
        "recognize_faces": False,
    },
]

# Use yolov8n.pt for much smoother dual-camera FPS; falls back to yolov8s.pt if missing
NANO_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")
SMALL_MODEL_PATH = os.path.join(BASE_DIR, "yolov8s.pt")
MODEL_PATH = NANO_MODEL_PATH if os.path.exists(NANO_MODEL_PATH) else SMALL_MODEL_PATH

TRACKER_CFG = "bytetrack.yaml"
CONF_THRESHOLD = 0.30
IMG_SIZE = 480
SMOOTH_WINDOW = 5

# Upper-body box ratios (head + shoulders/upper torso)
UPPER_BODY_HEIGHT_RATIO = 0.65
UPPER_BODY_WIDTH_RATIO = 0.80

# Stricter LBPH threshold (lower = closer match; raise slightly only if you aren't recognized)
THRESHOLD = 55.0
CONFIRM_FRAMES = 3          # Must match the same person across N checks before logging present
RECOGNIZE_EVERY_N = 3       # Run face recognition every 3rd frame to prevent lag

HAAR_SCALE = 1.2
HAAR_NEIGHBORS = 5
HAAR_MIN_SIZE = (75, 75)

# Project files
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer.yml")
PEOPLE_JSON_PATH = os.path.join(BASE_DIR, "people.json")
ATTENDANCE_CSV_PATH = os.path.join(BASE_DIR, "attendance.csv")
ACTIVITY_LOG_CSV_PATH = os.path.join(BASE_DIR, "camera_activity_log.csv")
# ==========================================


def load_face_system():
    cascade_file = (
        CASCADE_PATH
        if os.path.exists(CASCADE_PATH)
        else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    face_cascade = cv2.CascadeClassifier(cascade_file)
    if face_cascade.empty():
        sys.exit(f"Could not load {cascade_file}")

    if not os.path.exists(TRAINER_PATH):
        sys.exit("trainer.yml not found. Run train.py first.")

    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        sys.exit("cv2.face.LBPHFaceRecognizer_create not found. Install opencv-contrib-python.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_PATH)

    with open(PEOPLE_JSON_PATH, "r", encoding="utf-8") as fp:
        raw_people = json.load(fp)

    people = {}
    for k, v in raw_people.items():
        idx = int(k)
        if isinstance(v, dict):
            people[idx] = {
                "id": str(v.get("id", v.get("student_id", idx))),
                "name": str(v.get("name", f"Person_{idx}")),
            }
        else:
            text = str(v)
            if "_" in text:
                pid, name = text.split("_", 1)
            else:
                pid, name = str(idx), text
            people[idx] = {"id": pid, "name": name}

    return face_cascade, recognizer, people


class AttendanceDailyLogger:
    """Logs (ID, Name, Date, Time) once per person per day into attendance.csv."""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.logged_today = set()
        self.present_today = set()
        self.recent_banner = ""
        self.recent_banner_until = 0.0

    def log_attendance(self, pid: str, name: str) -> bool:
        today = datetime.now().date()
        key = (str(pid), today)
        if key in self.logged_today:
            return False

        self.logged_today.add(key)
        self.present_today.add(f"{name} (ID:{pid})")
        new_file = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["ID", "Name", "Date", "Time"])
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H:%M:%S")
            w.writerow([pid, name, date_str, time_str])

        self.recent_banner = f"PRESENT: {name} ID:{pid} ({time_str})"
        self.recent_banner_until = time.time() + 3.5
        print(f"[ATTENDANCE LOGGED] {name} ID:{pid} | {date_str} {time_str}")
        return True


class ActivityLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.last_logged_count = {}
        file_exists = os.path.exists(self.csv_path)
        self._file = open(self.csv_path, mode="a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if not file_exists:
            self._writer.writerow(["timestamp", "role", "in_view", "unique_ids_seen"])
            self._file.flush()

    def log_if_changed(self, role_key: str, in_view: int, unique_count: int):
        prev = self.last_logged_count.get(role_key)
        if prev != in_view:
            self.last_logged_count[role_key] = in_view
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._writer.writerow([now_str, role_key, in_view, unique_count])
            self._file.flush()

    def close(self):
        if self._file and not self._file.closed:
            self._file.close()


class CameraStream:
    def __init__(self, name: str, source, width: int, height: int):
        self.name = name
        self.source = source
        self.width = width
        self.height = height

        backend = (
            cv2.CAP_AVFOUNDATION
            if isinstance(source, int) and sys.platform == "darwin"
            else cv2.CAP_ANY
        )
        self.cap = cv2.VideoCapture(source, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {self.name} (source={self.source})")

        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._latest_frame = None
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)

    def start(self):
        self._thread.start()

    def _reader_loop(self):
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._latest_frame = frame

    def read_latest(self):
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop(self):
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


def recognize_faces_in_region(
    gray_frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    face_cascade,
    recognizer,
    people: dict,
    threshold: float,
):
    h_img, w_img = gray_frame.shape[:2]
    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w_img, x2)
    cy2 = min(h_img, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return []

    roi = gray_frame[cy1:cy2, cx1:cx2]
    faces = face_cascade.detectMultiScale(roi, HAAR_SCALE, HAAR_NEIGHBORS, minSize=HAAR_MIN_SIZE)
    results_out = []

    for (fx, fy, fw, fh) in faces:
        face = cv2.resize(roi[fy : fy + fh, fx : fx + fw], (200, 200))
        label, conf = recognizer.predict(face)
        if conf < threshold and label in people:
            p = people[label]
            results_out.append({
                "box": (cx1 + fx, cy1 + fy, cx1 + fx + fw, cy1 + fy + fh),
                "matched": True,
                "id": str(p["id"]),
                "name": str(p["name"]),
                "conf": float(conf),
            })
        else:
            results_out.append({
                "box": (cx1 + fx, cy1 + fy, cx1 + fx + fw, cy1 + fy + fh),
                "matched": False,
                "id": None,
                "name": "Unknown",
                "conf": float(conf),
            })

    return results_out


def draw_overlay(
    frame,
    gray_frame,
    detections,
    counts_deque: deque,
    seen_ids: set,
    cfg: dict,
    face_cascade,
    recognizer,
    people: dict,
    attendance_logger: AttendanceDailyLogger | None,
    threshold: float,
    run_face_now: bool,
    match_history: deque,
    last_stable_match: dict,
):
    now_count = 0
    color = cfg["box_color"]
    role_label = cfg["role_label"]
    do_recog = bool(cfg.get("recognize_faces", False)) and (recognizer is not None)
    h_frame, w_frame = frame.shape[:2]

    frame_matches = []
    if do_recog and gray_frame is not None:
        if run_face_now:
            if detections is not None and len(detections) > 0:
                xyxy_list = detections.xyxy.cpu().numpy()
                for box in xyxy_list:
                    x1, y1, x2, y2 = map(int, box[:4])
                    box_w = max(1, x2 - x1)
                    box_h = max(1, y2 - y1)
                    upper_h = int(box_h * UPPER_BODY_HEIGHT_RATIO)
                    upper_w = int(box_w * UPPER_BODY_WIDTH_RATIO)
                    cx = (x1 + x2) // 2
                    ux1, uy1 = cx - upper_w // 2, y1
                    ux2, uy2 = cx + upper_w // 2, y1 + upper_h
                    frame_matches.extend(
                        recognize_faces_in_region(
                            gray_frame, ux1, uy1, ux2, uy2, face_cascade, recognizer, people, threshold
                        )
                    )
            else:
                frame_matches = recognize_faces_in_region(
                    gray_frame, 0, 0, w_frame, h_frame, face_cascade, recognizer, people, threshold
                )

            best_m = min(
                (fm for fm in frame_matches if fm["matched"]),
                key=lambda item: item["conf"],
                default=None,
            )
            match_history.append(best_m["id"] if best_m else None)

            non_null = [m for m in match_history if m is not None]
            if non_null:
                top_id, top_count = Counter(non_null).most_common(1)[0]
                if top_count >= CONFIRM_FRAMES and best_m and best_m["id"] == top_id:
                    last_stable_match["data"] = best_m
                    last_stable_match["until"] = time.time() + 1.5
                elif top_count < CONFIRM_FRAMES:
                    last_stable_match["data"] = None

    stable_person = (
        last_stable_match.get("data")
        if time.time() <= last_stable_match.get("until", 0.0)
        else None
    )

    if detections is not None and len(detections) > 0:
        xyxy_list = detections.xyxy.cpu().numpy()
        ids_array = detections.id.int().cpu().numpy() if detections.id is not None else None

        for idx, box in enumerate(xyxy_list):
            x1, y1, x2, y2 = map(int, box[:4])
            now_count += 1

            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            upper_h = int(box_h * UPPER_BODY_HEIGHT_RATIO)
            upper_w = int(box_w * UPPER_BODY_WIDTH_RATIO)
            cx = (x1 + x2) // 2

            ux1 = cx - upper_w // 2
            uy1 = y1
            ux2 = cx + upper_w // 2
            uy2 = y1 + upper_h

            tid = int(ids_array[idx]) if ids_array is not None else None
            if tid is not None:
                seen_ids.add(tid)

            upper_label = f"#{tid}" if tid is not None else "Person"
            upper_color = color

            if do_recog and stable_person is not None:
                upper_color = (0, 255, 0)
                upper_label = f"{stable_person['name']} ID:{stable_person['id']} (c={stable_person['conf']:.0f})"
                if attendance_logger is not None:
                    attendance_logger.log_attendance(stable_person["id"], stable_person["name"])

            cv2.rectangle(frame, (ux1, uy1), (ux2, uy2), upper_color, 2)
            cv2.putText(
                frame,
                upper_label,
                (ux1, max(15, uy1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                upper_color,
                2,
            )

    if do_recog and stable_person is not None and now_count == 0:
        cv2.putText(
            frame,
            f"{stable_person['name']} ID:{stable_person['id']} (c={stable_person['conf']:.0f})",
            (10, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        if attendance_logger is not None:
            attendance_logger.log_attendance(stable_person["id"], stable_person["name"])

    counts_deque.append(now_count)
    smoothed = int(median(counts_deque))

    status_line = f"[{role_label}] In view: {smoothed} | IDs: {len(seen_ids)}"
    if do_recog and attendance_logger is not None:
        status_line += f" | Present: {len(attendance_logger.present_today)}"

    cv2.putText(frame, status_line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if do_recog and attendance_logger is not None and time.time() <= attendance_logger.recent_banner_until:
        cv2.putText(
            frame,
            attendance_logger.recent_banner,
            (10, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )

    return frame, smoothed, len(seen_ids)


def run_monitoring(threshold: float = THRESHOLD):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device, "| Model:", os.path.basename(MODEL_PATH), "| Threshold:", threshold)

    face_cascade, recognizer, people = load_face_system()
    print(f"Loaded trainer.yml and people.json ({len(people)} person/people).")

    models = []
    streams = []
    count_histories = []
    seen_id_sets = []
    match_histories = []
    last_stable_matches = []
    positioned_windows = set()

    activity_logger = ActivityLogger(ACTIVITY_LOG_CSV_PATH)
    attendance_logger = AttendanceDailyLogger(ATTENDANCE_CSV_PATH)

    try:
        for cfg in CAMERAS:
            print(f"Loading YOLO model for {cfg['window_title']}...")
            models.append(YOLO(MODEL_PATH))

            stream = CameraStream(
                name=cfg["window_title"],
                source=cfg["source"],
                width=cfg["width"],
                height=cfg["height"],
            )
            stream.start()
            streams.append(stream)
            count_histories.append(deque(maxlen=SMOOTH_WINDOW))
            seen_id_sets.append(set())
            match_histories.append(deque(maxlen=CONFIRM_FRAMES + 2))
            last_stable_matches.append({"data": None, "until": 0.0})

        print("Cameras started. Press 'q' to quit.")
        tick = 0
        while True:
            tick += 1
            run_face_now = (tick % RECOGNIZE_EVERY_N == 0)

            for cfg, model, stream, hist, seen_ids, m_hist, stable_ref in zip(
                CAMERAS,
                models,
                streams,
                count_histories,
                seen_id_sets,
                match_histories,
                last_stable_matches,
            ):
                frame = stream.read_latest()
                if frame is None:
                    continue

                gray = (
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if (cfg.get("recognize_faces") and run_face_now)
                    else None
                )

                results = model.track(
                    frame,
                    persist=True,
                    tracker=TRACKER_CFG,
                    classes=[0],
                    conf=CONF_THRESHOLD,
                    imgsz=IMG_SIZE,
                    device=device,
                    verbose=False,
                )
                boxes = results[0].boxes if results and len(results) > 0 else None

                annotated, smoothed, total_ids = draw_overlay(
                    frame,
                    gray,
                    boxes,
                    hist,
                    seen_ids,
                    cfg,
                    face_cascade,
                    recognizer,
                    people,
                    attendance_logger if cfg.get("recognize_faces") else None,
                    threshold=threshold,
                    run_face_now=run_face_now,
                    match_history=m_hist,
                    last_stable_match=stable_ref,
                )

                activity_logger.log_if_changed(cfg["key"], smoothed, total_ids)

                win_name = cfg["window_title"]
                cv2.imshow(win_name, annotated)
                if win_name not in positioned_windows:
                    cv2.moveWindow(win_name, cfg["win_x"], cfg["win_y"])
                    positioned_windows.add(win_name)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    except Exception as exc:
        print("ERROR:", repr(exc))
    finally:
        for stream in streams:
            stream.stop()
        activity_logger.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Fast, accurate smart AI attendance.")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="LBPH distance threshold (default: 55)")
    args = parser.parse_args()
    run_monitoring(threshold=args.threshold)


if __name__ == "__main__":
    main()