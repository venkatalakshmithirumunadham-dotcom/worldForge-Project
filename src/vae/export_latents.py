import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "vae"))

from vae_model import VAE

INPUT_DIR = ROOT / "dataset" / "processed" / "preprocessed"
CHECKPOINT = ROOT / "models" / "vae_model_v2.pth"
OUTPUT_DIR = ROOT / "results" / "latents"
OUTPUT_FILE = OUTPUT_DIR / "frame_latents.npz"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(INPUT_DIR.glob("frame_*.npy"))

    if not files:
        raise FileNotFoundError(f"No NPY files found in {INPUT_DIR}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    model = VAE(latent_dim=128).to(device)

    state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    latents = []
    frame_names = []

    with torch.no_grad():
        for file in files:
            image = np.load(file)

            if image.shape != (64, 64, 3):
                raise ValueError(f"Unexpected image shape in {file.name}: {image.shape}")

            tensor = torch.from_numpy(image).float()
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)

            _, mu, _ = model(tensor)

            latents.append(mu.cpu().numpy()[0])
            frame_names.append(file.stem)

    latent_array = np.stack(latents).astype(np.float32)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUTPUT_FILE,
        latents=latent_array,
        frame_names=np.array(frame_names)
    )

    print("LATENT EXPORT COMPLETE")
    print("Frames exported:", len(files))
    print("Latent shape:", latent_array.shape)
    print("Data type:", latent_array.dtype)
    print("Device:", device)
    print("Output:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
