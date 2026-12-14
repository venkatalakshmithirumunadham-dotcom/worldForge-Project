import sys
import torch
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, "src/vae")
from vae_model import VAE

device = torch.device("cpu")

files = sorted(Path("dataset/processed/preprocessed").glob("*.npy"))
image = np.load(files[0])

x = torch.tensor(image, dtype=torch.float32)
x = x.permute(2, 0, 1).unsqueeze(0)

model = VAE()
model.load_state_dict(
    torch.load("models/vae_model_v2.pth", map_location=device)
)
model.eval()

with torch.no_grad():
    reconstruction, mu, logvar = model(x)

original = image * 255
reconstructed = reconstruction.squeeze(0).permute(1, 2, 0).numpy() * 255

original = cv2.cvtColor(original.astype(np.uint8), cv2.COLOR_RGB2BGR)
reconstructed = cv2.cvtColor(reconstructed.astype(np.uint8), cv2.COLOR_RGB2BGR)

Path("results").mkdir(exist_ok=True)

cv2.imwrite("results/original.png", original)
cv2.imwrite("results/reconstructed.png", reconstructed)

print("Original image:", original.shape)
print("Reconstructed image:", reconstructed.shape)
print("Latent shape:", mu.shape)
print("Reconstruction images saved in results/")
