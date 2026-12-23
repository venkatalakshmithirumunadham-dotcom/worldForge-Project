import cv2
from pathlib import Path

video = Path(
    "dataset/raw/videos/MineRLNavigate-v0/"
    "v3_absolute_grape_changeling-12_2293-4124/recording.mp4"
)

output = Path("dataset/processed/heldout_frames_offset5")
output.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Could not open video")

frame_index = 0
saved_count = 0

try:
    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_index % 10 == 5:
            filename = output / f"heldout_{saved_count:05d}.jpg"
            if not cv2.imwrite(str(filename), frame):
                raise RuntimeError(f"Could not save {filename}")
            saved_count += 1

        frame_index += 1
finally:
    cap.release()

print("Total decoded frames:", frame_index)
print("Held-out frames saved:", saved_count)
print("Output folder:", output)
