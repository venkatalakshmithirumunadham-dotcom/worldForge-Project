import cv2
from skimage.metrics import structural_similarity as ssim

original = cv2.imread("results/original.png")
reconstructed = cv2.imread("results/reconstructed.png")

score = ssim(original, reconstructed, channel_axis=2)

print("SSIM Score:", score)
