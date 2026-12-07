import cv2
import json
import os

MODEL_FILE = "face_model.yml"
LABELS_FILE = "labels.json"
FACE_SIZE = (200, 200)

# Tune this value using your own tests.
# Lower LBPH distance generally means a closer match.
# Larger distance means a less similar match.
RECOGNITION_THRESHOLD = 70.0

# Check that training has been completed
if not os.path.isfile(MODEL_FILE):
    raise FileNotFoundError(
        "Model not found. Run python train.py first."
    )

if not os.path.isfile(LABELS_FILE):
    raise FileNotFoundError(
        "Labels not found. Run python train.py first."
    )

# Load the trained model and person names
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_FILE)

with open(LABELS_FILE, "r", encoding="utf-8") as file:
    label_names = json.load(file)

# Load the pretrained face detector
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

cascade_path = os.path.join(
    BASE_DIR,
    "haarcascade_frontalface_default.xml"
)

print("Cascade path:", cascade_path)
print("File exists:", os.path.isfile(cascade_path))

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError(
        f"Could not load face detector from: {cascade_path}"
    )

print("Face detector loaded successfully!")

# Open the laptop webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open webcam. Check camera permissions."
    )

print("Face recognition started.")
print("Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Extract the face from the current frame
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, FACE_SIZE)

            # Predict the person's numeric label and distance
            label_id, distance = recognizer.predict(face)

            if (
                str(label_id) in label_names
                and distance <= RECOGNITION_THRESHOLD
            ):
                name = label_names[str(label_id)]
                color = (0, 255, 0)
            else:
                name = "Unknown"
                color = (0, 0, 255)

            # Draw a rectangle around the detected face
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Display name and distance
            text = f"{name} | Distance: {distance:.1f}"

            cv2.putText(
                frame,
                text,
                (x, max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        cv2.imshow("Face Recognition System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Face recognition stopped.")