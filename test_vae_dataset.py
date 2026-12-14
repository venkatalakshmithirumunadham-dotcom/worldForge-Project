import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, "src/vae")
from vae_model import VAE

files = sorted(Path("dataset/processed/preprocessed").glob("*.npy"))[:4]

images = [np.load(f) for f in files]
batch = np.stack(images)

x = torch.tensor(batch, dtype=torch.float32)
x = x.permute(0, 3, 1, 2)

model = VAE()
model.eval()

with torch.no_grad():
    reconstruction, mu, logvar = model(x)

print("Dataset batch:", x.shape)
print("Reconstruction:", reconstruction.shape)
print("Latent representation:", mu.shape)
print("Reconstruction range:", reconstruction.min().item(), reconstruction.max().item())
