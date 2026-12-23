import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

sys.path.insert(0, "src/vae")
from vae_model import VAE

device = torch.device("cpu")

files = sorted(
    Path("dataset/processed/heldout_preprocessed_offset5").glob("*.npy")
)

if not files:
    raise RuntimeError("No held-out images found!")

model = VAE().to(device)
model.load_state_dict(
    torch.load("models/vae_model_v2.pth", map_location=device)
)
model.eval()

ssim_scores = []
mse_scores = []
psnr_scores = []

with torch.no_grad():
    for file in files:
        original = np.load(file).astype(np.float32)

        x = torch.tensor(original).permute(2, 0, 1).unsqueeze(0)
        reconstruction, _, _ = model(x)

        reconstructed = (
            reconstruction.squeeze(0)
            .permute(1, 2, 0)
            .numpy()
        )

        ssim_scores.append(
            ssim(original, reconstructed, channel_axis=2, data_range=1.0)
        )
        mse_scores.append(np.mean((original - reconstructed) ** 2))
        psnr_scores.append(
            psnr(original, reconstructed, data_range=1.0)
        )

print("Held-out images evaluated:", len(files))
print("Average SSIM:", np.mean(ssim_scores))
print("Average MSE:", np.mean(mse_scores))
print("Average PSNR:", np.mean(psnr_scores))

output = Path("results/heldout_vae_evaluation_v2.npz")
output.parent.mkdir(parents=True, exist_ok=True)

np.savez(
    output,
    ssim=ssim_scores,
    mse=mse_scores,
    psnr=psnr_scores
)

print("Results saved:", output)
