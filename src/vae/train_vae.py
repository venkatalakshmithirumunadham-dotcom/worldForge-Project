import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, "src/vae")
from vae_model import VAE
from vae_loss import vae_loss


class FrameDataset(Dataset):
    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.npy"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image = np.load(self.files[index])
        image = torch.tensor(image, dtype=torch.float32)
        return image.permute(2, 0, 1)


def main():
    dataset = FrameDataset("dataset/processed/preprocessed")

    if len(dataset) == 0:
        raise RuntimeError("No preprocessed frames found!")

    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = VAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    epochs = 20

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_reconstruction = 0.0
        total_kl = 0.0

        for images in loader:
            optimizer.zero_grad()

            reconstruction, mu, logvar = model(images)
            loss, recon_loss, kl_loss = vae_loss(
                reconstruction, images, mu, logvar
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_reconstruction += recon_loss.item()
            total_kl += kl_loss.item()

        batches = len(loader)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss / batches:.6f} | "
            f"Recon: {total_reconstruction / batches:.6f} | "
            f"KL: {total_kl / batches:.6f}"
        )

    Path("models").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "models/vae_model_v2.pth"
    )

    print("Training completed!")
    print("Model saved: models/vae_model_v2.pth")


if __name__ == "__main__":
    main()
