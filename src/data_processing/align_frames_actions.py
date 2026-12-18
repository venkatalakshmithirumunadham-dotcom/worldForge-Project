import cv2
import csv
import json
import hashlib
import numpy as np
from pathlib import Path

ROOT = Path.cwd()
EPISODE = ROOT / "dataset/raw/videos/MineRLNavigate-v0/v3_absolute_grape_changeling-12_2293-4124"
VIDEO = EPISODE / "recording.mp4"
NPZ = EPISODE / "rendered.npz"
JPG_DIR = ROOT / "dataset/processed/frames/forward"
NPY_DIR = ROOT / "dataset/processed/preprocessed"
OUT = ROOT / "results/alignment"

ACTIONS = ["forward", "back", "left", "right"]
INTERVAL = 10

def get_hash(img):
    return hashlib.sha256(img.tobytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    jpgs = sorted(JPG_DIR.glob("*.jpg"))
    npys = sorted(NPY_DIR.glob("*.npy"))

    hashes = {}
    for p in jpgs:
        img = cv2.imread(str(p))
        hashes.setdefault(get_hash(img), []).append(p.name)

    cap = cv2.VideoCapture(str(VIDEO))
    mapping = {}
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ok, encoded = cv2.imencode(".jpg", frame)
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            key = get_hash(decoded)
            if key in hashes and hashes[key]:
                mapping[hashes[key].pop(0)] = index
        index += 1

    cap.release()

    data = np.load(NPZ)
    actions = {a: data[f"action${a}"] for a in ACTIONS}

    rows = []
    obs_list, act_list, next_list = [], [], []
    full = partial = empty = 0

    for p in jpgs:
        if p.name not in mapping:
            continue

        start = mapping[p.name]
        available = max(0, min(INTERVAL, len(actions["forward"]) - start))
        end = start + available

        row = {
            "jpg_file": p.name,
            "original_frame_index": start,
            "action_steps_available": available
        }

        for a in ACTIONS:
            values = actions[a][start:end]
            row[a + "_active"] = int(np.sum(values == 1))
            row[a + "_invalid"] = int(np.sum((values != 0) & (values != 1)))

        rows.append(row)

        if available == 10:
            full += 1
        elif available > 0:
            partial += 1
        else:
            empty += 1

        next_name = f"frame_{int(start / 10) + 1:05d}.npy"
        current_npy = NPY_DIR / (p.stem + ".npy")
        next_npy = NPY_DIR / next_name

        if available == 10 and next_npy.exists() and current_npy.exists():
            obs = np.load(current_npy)
            obs_next = np.load(next_npy)

            if obs.shape == (64, 64, 3) and obs_next.shape == (64, 64, 3):
                sequence = np.stack(
                    [actions[a][start:start + 10] for a in ACTIONS],
                    axis=1
                )
                obs_list.append(obs)
                act_list.append(sequence)
                next_list.append(obs_next)

    with open(OUT / "frame_action_alignment.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if obs_list:
        np.savez_compressed(
            OUT / "temporal_training_pairs.npz",
            observation_t=np.asarray(obs_list, dtype=np.float32),
            action_sequence=np.asarray(act_list, dtype=np.int64),
            observation_t1=np.asarray(next_list, dtype=np.float32),
            action_names=np.asarray(ACTIONS)
        )

    distribution = {}
    for a in ACTIONS:
        v = actions[a]
        distribution[a] = {
            "active": int(np.sum(v == 1)),
            "inactive": int(np.sum(v == 0)),
            "invalid": int(np.sum((v != 0) & (v != 1))),
            "total": len(v)
        }

    report = {
        "decoded_video_frames": index,
        "jpg_count": len(jpgs),
        "npy_count": len(npys),
        "matched_jpg_count": len(mapping),
        "unmatched_jpg_count": len(jpgs) - len(mapping),
        "missing_npy_count": sum(
            not (NPY_DIR / (p.stem + ".npy")).exists() for p in jpgs
        ),
        "action_distribution": distribution,
        "full_intervals": full,
        "partial_intervals": partial,
        "intervals_without_actions": empty,
        "training_pairs": len(obs_list),
        "alignment_assumption": "Action step index is assumed to align with original video frame index from zero. Confirm against dataset timing documentation."
    }

    with open(OUT / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nALIGNMENT RESULTS")
    print("Decoded video frames:", index)
    print("JPG files:", len(jpgs))
    print("Matched JPG files:", len(mapping))
    print("Unmatched JPG files:", len(jpgs) - len(mapping))
    print("Full intervals:", full)
    print("Partial intervals:", partial)
    print("Intervals without actions:", empty)
    print("Training pairs:", len(obs_list))

    print("\nACTION DISTRIBUTION")
    for a, v in distribution.items():
        print(a, v)

    print("\nOutput folder:", OUT)

if __name__ == "__main__":
    main()
