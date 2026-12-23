import cv2
import numpy as np
from pathlib import Path

input_dir = Path("dataset/processed/heldout_frames_offset5")
output_dir = Path("dataset/processed/heldout_preprocessed_offset5")
output_dir.mkdir(parents=True, exist_ok=True)

count = 0

for image_path in sorted(input_dir.glob("*.jpg")):
    img = cv2.imread(str(image_path))

    if img is None:
        print("Skipping:", image_path.name)
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (64, 64))
    img = img.astype(np.float32) / 255.0

    np.save(output_dir / (image_path.stem + ".npy"), img)
    count += 1

print("Held-out preprocessing completed!")
print("Saved files:", count)
print("Output folder:", output_dir)
