import csv
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# DUAL CAMERA & 30-MINUTE BUNK RULE SETTINGS
# ==========================================
ATTENDANCE_CAM_SOURCE = 0        # Camera 1: First IN -> attendance.csv
MOVEMENT_CAM_SOURCE = 1          # Camera 2: IN / OUT & 30-min bunk timer

CAM_WIDTH = 640
CAM_HEIGHT = 480

WIN_ATT_TITLE = "Cam 1 - First-In Attendance"
WIN_MOV_TITLE = "Cam 2 - In/Out & 30m Bunk Watch"
WIN_ATT_POS = (0, 40)
WIN_MOV_POS = (660, 40)

THRESHOLD = 75.0                 # Lower = stricter LBPH match
HAAR_SCALE = 1.2
HAAR_NEIGHBORS = 5
HAAR_MIN_SIZE = (70, 70)

IN_OUT_COOLDOWN_SEC = 4.0        # Prevents rapid IN/OUT bounce while moving
OUT_AFTER_SEC = 3.0              # Seconds unseen before marking movement state OUT

# Real rule: 30 minutes (1800 seconds). Set to e.g. 15.0 temporarily for a quick demo test.
BUNK_COUNTDOWN_SEC = 30 * 60

CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer.yml")
PEOPLE_JSON_PATH = os.path.join(BASE_DIR, "people.json")

ATTENDANCE_CSV = os.path.join(BASE_DIR, "attendance.csv")
MOVEMENT_CSV = os.path.join(BASE_DIR, "movement_log.csv")
# ==========================================


def load_recognizer():
    cascade_file = (
        CASCADE_PATH
        if os.path.exists(CASCADE_PATH)
        else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    face_cascade = cv2.CascadeClassifier(cascade_file)
    if face_cascade.empty():
        sys.exit(f"Could not load {cascade_file}")

    if not os.path.exists(TRAINER_PATH):
        sys.exit("trainer.yml not found. Run enroll_and_train.py or train.py first.")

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


class CameraStream:
    def __init__(self, name: str, source, width: int, height: int):
        self.name = name
        self.source = source
        backend = (
            cv2.CAP_AVFOUNDATION
            if isinstance(source, int) and sys.platform == "darwin"
            else cv2.CAP_ANY
        )
        self.cap = cv2.VideoCapture(source, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {self.name} (source={source})")

        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap and self.cap.isOpened():
            self.cap.release()


class AttendanceBook:
    """Manages daily first-IN attendance and updates BUNKED status in attendance.csv."""

    FIELDNAMES = ["ID", "Name", "Date", "First_In_Time", "Status", "Out_Time", "Bunk_Time"]

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.present_pids_today = set()
        self.bunked_pids_today = set()
        self.display_rows = []
        self.banner = ""
        self.banner_until = 0.0
        self._load_today()

    def _load_today(self):
        today_str = datetime.now().strftime("%Y-%m-%d")
        if not os.path.exists(self.csv_path):
            return
        try:
            with open(self.csv_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("Date") == today_str:
                        pid = str(row.get("ID", "")).strip()
                        name = str(row.get("Name", "")).strip()
                        t_str = str(row.get("First_In_Time") or row.get("Time") or "").strip()
                        status = str(row.get("Status", "PRESENT")).strip()
                        if pid:
                            self.present_pids_today.add(pid)
                            if status == "BUNKED":
                                self.bunked_pids_today.add(pid)
                            self.display_rows.append(f"{name} (ID:{pid}) @ {t_str} [{status}]")
        except Exception:
            pass

    def mark_first_in(self, pid: str, name: str):
        if pid in self.present_pids_today:
            return False

        now = datetime.now()
        is_new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            if is_new:
                w.writeheader()
            w.writerow({
                "ID": pid,
                "Name": name,
                "Date": date_str,
                "First_In_Time": time_str,
                "Status": "PRESENT",
                "Out_Time": "",
                "Bunk_Time": "",
            })

        self.present_pids_today.add(pid)
        entry = f"{name} (ID:{pid}) @ {time_str} [PRESENT]"
        self.display_rows.append(entry)
        self.banner = f"ATTENDANCE PRESENT: {entry}"
        self.banner_until = time.time() + 3.0
        print(f"[FIRST IN -> PRESENT] {entry}")
        return True

    def record_out_time(self, pid: str, out_time_str: str):
        today_str = datetime.now().strftime("%Y-%m-%d")
        if not os.path.exists(self.csv_path):
            return
        updated = False
        rows = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or self.FIELDNAMES
            for col in self.FIELDNAMES:
                if col not in fieldnames:
                    fieldnames.append(col)
            for row in reader:
                if str(row.get("ID", "")).strip() == str(pid) and row.get("Date") == today_str:
                    if row.get("Status") != "BUNKED":
                        row["Out_Time"] = out_time_str
                        updated = True
                rows.append(row)

        if updated:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    def mark_bunked(self, pid: str, name: str):
        if pid in self.bunked_pids_today:
            return False

        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        bunk_time_str = now.strftime("%H:%M:%S")
        updated = False
        rows = []

        if os.path.exists(self.csv_path):
            with open(self.csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or self.FIELDNAMES
                for col in self.FIELDNAMES:
                    if col not in fieldnames:
                        fieldnames.append(col)
                for row in reader:
                    if str(row.get("ID", "")).strip() == str(pid) and row.get("Date") == today_str:
                        row["Status"] = "BUNKED"
                        row["Bunk_Time"] = bunk_time_str
                        updated = True
                    rows.append(row)

        if updated:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        else:
            # If someone was never logged in attendance.csv yet, still record BUNKED row
            is_new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                if is_new:
                    w.writeheader()
                w.writerow({
                    "ID": pid,
                    "Name": name,
                    "Date": today_str,
                    "First_In_Time": "",
                    "Status": "BUNKED",
                    "Out_Time": "",
                    "Bunk_Time": bunk_time_str,
                })

        self.bunked_pids_today.add(pid)
        self.banner = f"STATUS UPDATED -> BUNKED: {name} (ID:{pid}) at {bunk_time_str}"
        self.banner_until = time.time() + 4.0
        print(f"[30m EXPIRED -> BUNKED IN CSV] {name} (ID:{pid}) at {bunk_time_str}")
        return True


class MovementAndBunkTimer:
    """Tracks IN/OUT and runs a 30-minute countdown after OUT until re-entry (IN)."""

    def __init__(self, csv_path: str, cooldown_sec: float = 4.0, countdown_sec: float = 1800.0):
        self.csv_path = csv_path
        self.cooldown_sec = cooldown_sec
        self.countdown_sec = countdown_sec

        self.state = {}              # pid -> "IN" or "OUT"
        self.last_event_ts = {}      # pid -> monotonic timestamp of last IN/OUT event
        self.last_seen_ts = {}       # pid -> monotonic timestamp when last seen in frame
        self.out_deadline_ts = {}    # pid -> monotonic deadline (out_ts + 1800s) when currently OUT
        self.bunk_logged_ts = {}     # pid -> monotonic timestamp when BUNKED was triggered
        self.banner = ""
        self.banner_until = 0.0

    def _log_move(self, pid: str, name: str, direction: str) -> str:
        now = datetime.now()
        is_new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["ID", "Name", "Date", "Time", "Direction"])
            w.writerow([pid, name, date_str, time_str, direction])

        self.banner = f"[{direction}] {name} (ID:{pid}) @ {time_str}"
        self.banner_until = time.time() + 2.5
        print(f"[MOVEMENT] {self.banner}")
        return time_str

    def saw_person(self, pid: str, name: str):
        now_ts = time.monotonic()
        self.last_seen_ts[pid] = now_ts

        # Re-entry within the 30-minute window cancels the bunk countdown
        had_timer = pid in self.out_deadline_ts
        self.out_deadline_ts.pop(pid, None)

        prev_state = self.state.get(pid)
        prev_ts = self.last_event_ts.get(pid, 0.0)
        if prev_state != "IN" and (now_ts - prev_ts) >= self.cooldown_sec:
            self.state[pid] = "IN"
            self.last_event_ts[pid] = now_ts
            self._log_move(pid, name, "IN")
            if had_timer:
                print(f"[RE-ENTRY IN TIME] {name} (ID:{pid}) returned before 30m expired.")

    def update_exits_and_timers(self, names_by_pid: dict, attendance_book: AttendanceBook, out_after_sec: float = 3.0):
        now_ts = time.monotonic()

        # 1. Check if someone currently IN has left the frame long enough to start the 30m countdown
        for pid, cur_state in list(self.state.items()):
            seen_ts = self.last_seen_ts.get(pid, 0.0)
            prev_ts = self.last_event_ts.get(pid, 0.0)
            if (
                cur_state == "IN"
                and (now_ts - seen_ts) >= out_after_sec
                and (now_ts - prev_ts) >= self.cooldown_sec
            ):
                self.state[pid] = "OUT"
                self.last_event_ts[pid] = now_ts
                self.out_deadline_ts[pid] = now_ts + self.countdown_sec
                name = names_by_pid.get(pid, f"Person_{pid}")
                out_time_str = self._log_move(pid, name, "OUT")
                attendance_book.record_out_time(pid, out_time_str)
                print(f"[30m COUNTDOWN STARTED] {name} (ID:{pid}) has 30m to re-enter.")

        # 2. Check active 30-minute countdowns
        active_timers = []
        for pid, deadline_ts in list(self.out_deadline_ts.items()):
            name = names_by_pid.get(pid, f"Person_{pid}")
            remaining = deadline_ts - now_ts
            if remaining > 0:
                mins = int(remaining // 60)
                secs = int(remaining % 60)
                active_timers.append(f"{name}: {mins:02d}:{secs:02d} left")
            else:
                # 30 minutes elapsed without re-entry -> mark BUNKED in CSV
                self.out_deadline_ts.pop(pid, None)
                self.bunk_logged_ts[pid] = now_ts
                self._log_move(pid, name, "BUNKED")
                attendance_book.mark_bunked(pid, name)

        return active_timers


def recognize_frame(frame, face_cascade, recognizer, people, threshold):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, HAAR_SCALE, HAAR_NEIGHBORS, minSize=HAAR_MIN_SIZE
    )
    matches = []
    for (x, y, w, h) in faces:
        roi = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
        label, conf = recognizer.predict(roi)
        if conf < threshold and label in people:
            p = people[label]
            pid = str(p["id"])
            name = str(p["name"])
            color = (0, 255, 0)
            label_txt = f"{name} ID:{pid} ({conf:.0f})"
            matches.append((pid, name, conf))
        else:
            color = (0, 0, 255)
            label_txt = f"Unknown ({conf:.0f})"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame, label_txt, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
    return frame, matches


def main():
    face_cascade, recognizer, people = load_recognizer()
    names_by_pid = {str(p["id"]): str(p["name"]) for p in people.values()}

    cam_att = CameraStream(WIN_ATT_TITLE, ATTENDANCE_CAM_SOURCE, CAM_WIDTH, CAM_HEIGHT)
    cam_mov = CameraStream(WIN_MOV_TITLE, MOVEMENT_CAM_SOURCE, CAM_WIDTH, CAM_HEIGHT)

    cam_att.start()
    cam_mov.start()

    att_book = AttendanceBook(ATTENDANCE_CSV)
    mov_timer = MovementAndBunkTimer(
        MOVEMENT_CSV,
        cooldown_sec=IN_OUT_COOLDOWN_SEC,
        countdown_sec=BUNK_COUNTDOWN_SEC,
    )

    positioned = set()
    print(f"Running with {BUNK_COUNTDOWN_SEC:.0f}s bunk countdown. Press 'q' to quit.")

    try:
        while True:
            # Camera 1: First IN -> attendance.csv
            f_att = cam_att.read()
            if f_att is not None:
                vis_att, matched_att = recognize_frame(
                    f_att, face_cascade, recognizer, people, THRESHOLD
                )
                for pid, name, _ in matched_att:
                    att_book.mark_first_in(pid, name)

                cv2.putText(
                    vis_att,
                    f"FIRST-IN ATTENDANCE | Present: {len(att_book.present_pids_today)} | Bunked: {len(att_book.bunked_pids_today)}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )
                y_line = 52
                for item in att_book.display_rows[-4:]:
                    cv2.putText(
                        vis_att,
                        item,
                        (10, y_line),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                    y_line += 20

                if time.time() <= att_book.banner_until:
                    cv2.putText(
                        vis_att,
                        att_book.banner,
                        (10, vis_att.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 255, 255),
                        2,
                    )

                cv2.imshow(WIN_ATT_TITLE, vis_att)
                if WIN_ATT_TITLE not in positioned:
                    cv2.moveWindow(WIN_ATT_TITLE, WIN_ATT_POS[0], WIN_ATT_POS[1])
                    positioned.add(WIN_ATT_TITLE)

            # Camera 2: IN / OUT + 30-Minute Bunk Countdown
            f_mov = cam_mov.read()
            if f_mov is not None:
                vis_mov, matched_mov = recognize_frame(
                    f_mov, face_cascade, recognizer, people, THRESHOLD
                )
                for pid, name, _ in matched_mov:
                    mov_timer.saw_person(pid, name)

                active_timers = mov_timer.update_exits_and_timers(
                    names_by_pid, att_book, out_after_sec=OUT_AFTER_SEC
                )

                cv2.putText(
                    vis_mov,
                    "IN / OUT & 30m BUNK TIMER",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 215, 255),
                    2,
                )

                y_timer = 54
                for t_txt in active_timers[:3]:
                    cv2.putText(
                        vis_mov,
                        f"TIMER: {t_txt}",
                        (10, y_timer),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.56,
                        (0, 180, 255),
                        2,
                    )
                    y_timer += 22

                for pid in sorted(att_book.bunked_pids_today):
                    b_name = names_by_pid.get(pid, pid)
                    cv2.putText(
                        vis_mov,
                        f"STATUS: BUNKED ({b_name})",
                        (10, y_timer),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 0, 255),
                        2,
                    )
                    y_timer += 22

                if time.time() <= mov_timer.banner_until:
                    cv2.putText(
                        vis_mov,
                        mov_timer.banner,
                        (10, vis_mov.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (0, 255, 255),
                        2,
                    )

                cv2.imshow(WIN_MOV_TITLE, vis_mov)
                if WIN_MOV_TITLE not in positioned:
                    cv2.moveWindow(WIN_MOV_TITLE, WIN_MOV_POS[0], WIN_MOV_POS[1])
                    positioned.add(WIN_MOV_TITLE)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cam_att.stop()
        cam_mov.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()