import cv2
import os
import re

# Folder for all registered people
DATASET_DIR = "dataset"

# Load OpenCV's pretrained face detector
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
cascade_path = os.path.join(
    BASE_DIR,
    "haarcascade_frontalface_default.xml"
)

if not os.path.isfile(cascade_path):
    url = (
        "https://raw.githubusercontent.com/opencv/"
        "opencv/4.x/data/haarcascades/"
        "haarcascade_frontalface_default.xml"
    )
    urllib.request.urlretrieve(url, cascade_path)

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    raise RuntimeError(f"Could not load cascade: {cascade_path}")

print("Haar Cascade loaded successfully!")

# Ask for the person's name
name = input("Enter the person's name: ").strip()

if not name:
    raise ValueError("Name cannot be empty.")

# Remove characters that are invalid in Windows folder names
folder_name = re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .")

if not folder_name:
    raise ValueError("Please enter a valid folder name.")

person_dir = os.path.join(DATASET_DIR, folder_name)
os.makedirs(person_dir, exist_ok=True)

# Count existing images so new captures don't overwrite them
existing = [
    f for f in os.listdir(person_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]
image_count = len(existing)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("\nRegistration started.")
print("S = save the detected face")
print("Q = quit registration")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        # Find the largest detected face
        largest_face = None

        if len(faces) > 0:
            largest_face = max(
                faces,
                key=lambda box: box[2] * box[3]
            )

            x, y, w, h = largest_face

            cv2.rectangle(
                frame, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, name, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

        cv2.putText(
            frame,
            f"Saved images: {image_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 0), 2
        )

        cv2.imshow("Face Registration", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            if largest_face is None:
                print("No face detected. Try again.")
                continue

            x, y, w, h = largest_face

            # Crop and normalize the face
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (200, 200))

            image_count += 1
            image_path = os.path.join(
                person_dir,
                f"face_{image_count:03d}.jpg"
            )

            if cv2.imwrite(image_path, face):
                print(f"Saved: {image_path}")
            else:
                image_count -= 1
                print("Could not save the image.")

        elif key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print(f"\nRegistration finished. Saved {image_count} images.")