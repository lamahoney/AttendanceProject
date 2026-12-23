import cv2, os, sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
face_cascade = cv2.CascadeClassifier(os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml"))
if face_cascade.empty():
    sys.exit("Could not load haarcascade_frontalface_default.xml")

person_id = input("Enter your ID: ").strip()
name = input("Enter your name: ").strip()

folder = os.path.join(BASE_DIR, "dataset", f"{person_id}_{name}")
os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    sys.exit("Could not open camera")

count = 0
TARGET = 40
while count < TARGET:
    ret, frame = cap.read()
    if not ret:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    for (x, y, w, h) in faces[:1]:
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        cv2.imwrite(os.path.join(folder, f"{count}.jpg"), face)
        count += 1
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"Saved {count}/{TARGET}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Capture", frame)
    if cv2.waitKey(100) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Done. Images saved in", folder)