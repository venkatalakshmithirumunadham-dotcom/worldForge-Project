import torch
import torch.nn.functional as F


def vae_loss(reconstruction, original, mu, logvar):
    reconstruction_loss = F.mse_loss(
        reconstruction,
        original,
        reduction="mean"
    )

    kl_loss = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    beta = 0.001

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss
