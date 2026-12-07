import cv2
import os
import json
import numpy as np

DATASET_DIR = "dataset"
MODEL_FILE = "face_model.yml"
LABELS_FILE = "labels.json"
FACE_SIZE = (200, 200)

if not hasattr(cv2, "face"):
    raise RuntimeError(
        "LBPH is unavailable. Install opencv-contrib-python "
        "in the active virtual environment."
    )

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        "Dataset folder not found. Run register_faces.py first."
    )

# Each person's folder receives a numeric label
people = sorted(
    name for name in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, name))
)

if not people:
    raise RuntimeError(
        "No registered people found in the dataset folder."
    )

face_images = []
face_labels = []
label_names = {}

for label_id, person_name in enumerate(people):
    person_dir = os.path.join(DATASET_DIR, person_name)
    label_names[str(label_id)] = person_name

    image_count = 0

    for filename in os.listdir(person_dir):
        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(person_dir, filename)
        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        image = cv2.resize(image, FACE_SIZE)

        face_images.append(image)
        face_labels.append(label_id)
        image_count += 1

    print(f"{person_name}: {image_count} images")

if not face_images:
    raise RuntimeError(
        "No usable images found. Register at least one person."
    )

# Create and train the LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

recognizer.train(
    face_images,
    np.array(face_labels, dtype=np.int32)
)

# Save the trained model
recognizer.write(MODEL_FILE)

# Save the numeric-label-to-name mapping
with open(LABELS_FILE, "w", encoding="utf-8") as file:
    json.dump(label_names, file, indent=4)

print("\nTraining completed successfully!")
print(f"Model saved to: {MODEL_FILE}")
print(f"Labels saved to: {LABELS_FILE}")
print(f"People registered: {len(people)}")
print(f"Total training images: {len(face_images)}")