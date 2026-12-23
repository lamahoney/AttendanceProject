import json
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAINER_PATH = os.path.join(BASE_DIR, "trainer.yml")
PEOPLE_JSON_PATH = os.path.join(BASE_DIR, "people.json")
CASCADE_FILE = (
    os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
    if os.path.exists(os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml"))
    else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

PERSON_ID = "1"
PERSON_NAME = "Honey Lama"
FOLDER_NAME = f"{PERSON_ID}_{PERSON_NAME.replace(' ', '_')}"
SAMPLES_TARGET = 40


def capture_samples(face_cascade):
    person_dir = os.path.join(DATASET_DIR, FOLDER_NAME)
    os.makedirs(person_dir, exist_ok=True)

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        sys.exit("Could not open camera 0.")

    print(f"Capturing {SAMPLES_TARGET} samples for {PERSON_NAME} (ID:{PERSON_ID}).")
    print("Move your head slightly left/right/up/down. Press 'q' to stop early.")

    saved = 0
    last_save = 0.0
    while saved < SAMPLES_TARGET:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if time.monotonic() - last_save >= 0.12:
                face_crop = cv2.resize(gray[y : y + h, x : x + w], (200, 200))
                saved += 1
                img_path = os.path.join(person_dir, f"img_{saved:03d}.jpg")
                cv2.imwrite(img_path, face_crop)
                last_save = time.monotonic()
                break

        cv2.putText(
            frame,
            f"Captured: {saved}/{SAMPLES_TARGET} (move head gently)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Enroll Face", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def train_model(face_cascade):
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        sys.exit("cv2.face.LBPHFaceRecognizer_create not found. Install opencv-contrib-python.")

    faces = []
    labels = []
    people = {}

    if not os.path.isdir(DATASET_DIR):
        sys.exit("No dataset folder found.")

    label_idx = 0
    for sub in sorted(os.listdir(DATASET_DIR)):
        sub_path = os.path.join(DATASET_DIR, sub)
        if not os.path.isdir(sub_path):
            continue

        image_files = [
            f for f in sorted(os.listdir(sub_path))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not image_files:
            continue

        if "_" in sub:
            pid, pname = sub.split("_", 1)
            pname = pname.replace("_", " ")
        else:
            pid, pname = str(label_idx + 1), sub

        people[str(label_idx)] = {"id": pid, "name": pname}
        for fname in image_files:
            img = cv2.imread(os.path.join(sub_path, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            detected = face_cascade.detectMultiScale(img, 1.1, 3, minSize=(40, 40))
            if len(detected) > 0:
                x, y, w, h = detected[0]
                roi = cv2.resize(img[y : y + h, x : x + w], (200, 200))
            else:
                roi = cv2.resize(img, (200, 200))
            faces.append(roi)
            labels.append(label_idx)

        label_idx += 1

    if not faces:
        sys.exit("No valid face images found in dataset/.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.write(TRAINER_PATH)

    with open(PEOPLE_JSON_PATH, "w", encoding="utf-8") as fp:
        json.dump(people, fp, indent=2)

    print(f"Trained {len(faces)} samples across {len(people)} person(s).")
    print(f"Saved: {TRAINER_PATH} and {PEOPLE_JSON_PATH}")


def main():
    face_cascade = cv2.CascadeClassifier(CASCADE_FILE)
    if face_cascade.empty():
        sys.exit(f"Could not load cascade: {CASCADE_FILE}")

    capture_samples(face_cascade)
    train_model(face_cascade)


if __name__ == "__main__":
    main()