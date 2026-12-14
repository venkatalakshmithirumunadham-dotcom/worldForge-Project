# VAE Reconstruction Results - Member 2

## Dataset
- Dataset: MineRL Navigate-v0
- Environment: Minecraft
- Training images: 184
- Input size: 64 x 64 RGB
- Model: Custom Convolutional 2D VAE
- Training: 20 epochs

## Evaluation Results
- Average SSIM: 0.39287046
- Average MSE: 0.006610596
- Average PSNR: 22.0824459228168 dB

## Output Files
- original.png
- reconstructed.png
- comparison_v2.png
- vae_evaluation_v2.npz

## Observations
- Original image is sharper than the reconstructed image.
- Overall layout and major color regions are preserved.
- Fine details and some pixel-level edges are blurred.
- The encoder-latent-decoder pipeline executed successfully.

## Conclusion
The custom 2D VAE preprocessing and reconstruction pipeline
was successfully trained and evaluated on 184 MineRL frames.

Note: These metrics are training-set reconstruction results,
not unseen-data generalization results.

## Future Improvements
- Evaluate on unseen frames.
- Experiment with higher input resolution.
- Explore pretrained video VAE integration.
- Explore temporal video encoding.
