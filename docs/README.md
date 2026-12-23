WorldForge – Member 2: Dataset & Video Processing

1. Overview

This document describes the dataset preparation, video frame extraction, image preprocessing, frame-action alignment, temporal training data generation, VAE implementation, latent representation export, and held-out VAE evaluation completed by Member 2.

2. Dataset Information

- Dataset: MineRLNavigate-v0
- Source: https://zenodo.org/records/12659939
- Selected episode: "v3_absolute_grape_changeling-12_2293-4124"
- Video file: "recording.mp4"
- Action data: "rendered.npz"
- Metadata: "metadata.json"
- Decoded video frames: 1,833
- Video resolution: 64 × 64
- Video FPS: 20

The selected episode contains video observations and corresponding action arrays.

3. Video Frame Extraction

Video frames were extracted using OpenCV.

- Sampling interval: Every 10th original video frame.
- Extracted JPG frames: 184
- Output directory: "dataset/processed/frames/forward/"
- Naming format: "frame_00000.jpg", "frame_00001.jpg", etc.

Original frame indices were verified through JPEG re-encoding and pixel matching.

The extracted frames map to original video indices 0, 10, 20, ..., 1830.

4. Image Preprocessing

The extracted images were preprocessed using Python, OpenCV, and NumPy.

Preprocessing operations:

1. Read the extracted JPG images.
2. Convert BGR images to RGB.
3. Resize images to 64 × 64.
4. Convert pixel values to float32.
5. Normalize pixel values to the range [0, 1].
6. Save preprocessed arrays as NPY files.

Results:

- JPG frames: 184
- Preprocessed NPY files: 184
- Image shape: "(64, 64, 3)"
- Data type: "float32"

Output directory: "dataset/processed/preprocessed/"

5. Frame–Action Alignment

Action information was extracted from "rendered.npz".

Four binary action channels were considered:

Dataset action| Keyboard equivalent
forward| W
back| S
left| A
right| D

Each pair of consecutive sampled observations covers a 10-step action interval.

The action representation preserves all four channels independently because multiple actions can be active during the same interval.

The original frame mapping and action intervals were verified.

Alignment results:

- Matched JPG frames: 184
- Unmatched JPG frames: 0
- Complete 10-step intervals: 179
- Partial intervals: 1
- Complete temporal training pairs: 179

The final observation cannot form a next-frame pair without a subsequent observation.

6. Action Distribution

Action counts across the selected episode:

Action| Active steps| Inactive steps| Invalid
Forward| 869| 923| 0
Backward| 97| 1695| 0
Left| 248| 1544| 0
Right| 269| 1523| 0

These action channels are independent and their active counts are not mutually exclusive.

7. Temporal Training Data

Temporal training pairs were generated for next-frame prediction.

Each training sample contains:

- "observation_t": Current preprocessed observation.
- "action_sequence": Actions across the 10-step interval.
- "observation_t1": Next preprocessed observation.

Generated data:

Array| Shape
observation_t| "(179, 64, 64, 3)"
action_sequence| "(179, 10, 4)"
observation_t1| "(179, 64, 64, 3)"

Output file:

"results/alignment/temporal_training_pairs.npz"

8. VAE Implementation

A custom convolutional 2D Variational Autoencoder was implemented for image encoding and reconstruction.

- Input image: 64 × 64 RGB
- Latent dimension: 128
- Encoder: Convolutional layers
- Decoder: Transposed convolutional layers
- Training loss: MSE reconstruction loss with KL divergence regularization

Model checkpoint:

"models/vae_model_v2.pth"

The encoder and decoder were tested with individual images and batches.

Note: This is an image-based 2D VAE, not a pretrained video VAE or an action-conditioned DiT model.

9. VAE Reconstruction Evaluation

VAE V2 was evaluated using Google Colab with an NVIDIA Tesla T4 GPU.

Metric| Result
MSE| 0.006600455
PSNR| 22.0764 dB
SSIM| 0.39231628

Evaluation details:

- Evaluated frames: 184
- Image resolution: 64 × 64 RGB
- Device: CUDA
- GPU: NVIDIA Tesla T4

These results describe reconstruction on the evaluated training dataset frames and do not establish generalization to unseen data.

10. Held-Out Dataset Preparation

A separate held-out dataset was prepared to evaluate VAE reconstruction on frames excluded from the original training-frame set.

Dataset preparation details:

- Source: MineRLNavigate-v0
- Selected episode: "v3_absolute_grape_changeling-12_2293-4124"
- Sampling offset: 5
- Sampling interval: Every 10 original video frames
- Original frame indices: 5, 15, 25, ..., 1825
- Held-out JPG frames extracted: 183
- Preprocessed NPY files: 183
- Image shape: "(64, 64, 3)"
- Data type: "float32"

Output directories:

- "dataset/processed/heldout_frames_offset5/"
- "dataset/processed/heldout_preprocessed_offset5/"

The original training JPG and NPY files were not modified.

11. Held-Out VAE Evaluation

The trained VAE V2 checkpoint was evaluated on the 183 held-out preprocessed images using Google Colab.

Evaluation environment:

- Platform: Google Colab
- GPU: NVIDIA Tesla T4
- Device: CUDA
- Model: Custom convolutional VAE V2
- Evaluated held-out images: 183

Held-Out Reconstruction Metrics

Metric| Result
SSIM| 0.36163038
MSE| 0.008321958
PSNR| 21.4123 dB

Training vs Held-Out Comparison

Metric| Training Set| Held-Out Set
SSIM| 0.39231628| 0.36163038
MSE| 0.006600455| 0.008321958
PSNR| 22.0764 dB| 21.4123 dB

The held-out reconstruction metrics are lower than the training-set reconstruction metrics.

Evaluation limitation: The held-out frames are alternate temporal samples from the same selected MineRL episode. They were excluded from the original training-frame set, but they are not from a completely unseen episode. Therefore, this evaluation checks reconstruction on held-out frames within the same recording and does not establish cross-episode generalization.

Evaluation output:

"results/heldout_vae_evaluation_v2.npz"

12. Latent Representation Export

Latent representations were exported using the trained VAE encoder.

The encoder's mean vector ("mu") was used to obtain deterministic latent representations.

- Number of frames: 184
- Latent dimension: 128
- Output shape: "(184, 128)"
- Data type: "float32"

Output file:

"results/latents/frame_latents.npz"

Export script:

"src/vae/export_latents.py"

13. Important Source Files and Outputs

Source Code

- "src/data_processing/extract_frames.py"
- "src/data_processing/preprocess_frames.py"
- "src/data_processing/align_frames_actions.py"
- "src/data_processing/extract_heldout_frames.py"
- "src/data_processing/preprocess_heldout_frames.py"
- "src/vae/vae_model.py"
- "src/vae/train_vae.py"
- "src/vae/export_latents.py"
- "evaluate_vae_heldout.py"

Generated Outputs

- "results/alignment/frame_action_alignment.csv"
- "results/alignment/temporal_training_pairs.npz"
- "results/alignment/validation_report.json"
- "results/latents/frame_latents.npz"
- "results/colab_gpu_evaluation.txt"
- "results/heldout_vae_evaluation_v2.npz"

14. Completed Work

1. MineRLNavigate-v0 dataset preparation.
2. Video frame extraction.
3. 64 × 64 RGB image preprocessing.
4. Original frame-index verification.
5. Forward, backward, left, and right action analysis.
6. Frame-action alignment.
7. Temporal training pair generation.
8. Dataset validation.
9. Custom 2D VAE implementation and testing.
10. VAE reconstruction evaluation.
11. Latent representation export.
12. Held-out dataset extraction and preprocessing.
13. Held-out VAE reconstruction evaluation.
14. Source code and generated evaluation outputs pushed to GitHub.

15. Pending Work

1. Final integration testing with other team modules.
2. Integration of action-conditioned world-model components.
3. Additional evaluation on completely unseen episodes, if required.

16. GitHub Repository

Repository:

https://github.com/venkatalakshmithirumunadham-dotcom/worldForge-Project

Latest branch: "main"

Latest reported commit: "2ef3d3a" – Add held-out VAE evaluation.

The raw MineRL dataset and intermediate held-out dataset files are excluded from the GitHub commit. The repository contains the processing scripts and generated outputs listed above.

---

Member 2 – Dataset & Video Processing

WorldForge – Action-Conditioned Generative World Model Simulator