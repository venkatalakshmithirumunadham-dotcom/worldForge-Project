Pretrained Video VAE Research – CogVideoX



1\. Objective



Explore and test a suitable pretrained Video Variational Autoencoder (VAE) for the WorldForge action-conditioned generative world model.



2\. Selected Model



\- Model: CogVideoX 3D Causal VAE

\- Checkpoint: THUDM/CogVideoX-2b

\- Component: vae

\- Framework: Hugging Face Diffusers

\- Model architecture: 3D Convolutional VAE



3\. Architecture



CogVideoX uses a 3D causal VAE to compress video in both spatial and temporal dimensions.



\- Input channels: 3 (RGB)

\- Latent channels: 16

\- Temporal compression: 4×

\- Spatial compression: 8×

\- Encoder: 3D convolutional encoder

\- Decoder: 3D convolutional decoder



4\. Input and Output Requirements



Input:



\- RGB video clips.

\- Video tensor format: (batch, channels, frames, height, width).

\- Preprocessing and normalization must follow pretrained model requirements.



Encoder output:



\- Compressed spatiotemporal latent representations.

\- Latent distribution containing mean and variance information.



Decoder output:



\- Reconstructed video frames.



5\. Loading the Pretrained Model



Tested using Hugging Face Diffusers:



import torch

from diffusers import AutoencoderKLCogVideoX



vae = AutoencoderKLCogVideoX.from\_pretrained(

&#x20;   "THUDM/CogVideoX-2b",

&#x20;   subfolder="vae",

&#x20;   torch\_dtype=torch.float16

).to("cuda")



vae.eval()



6\. Relevance to WorldForge



WorldForge uses MineRL video data with associated keyboard actions.



A pretrained 3D VAE is relevant because it can encode spatial and temporal video information into compressed latent representations.



These representations may be used by a downstream action-conditioned world model.



7\. Compatibility Considerations



\- Existing WorldForge preprocessed frames have 64×64 resolution.

\- CogVideoX model configuration documents a default sample resolution of 480×720.

\- Initial compatibility tests were performed using 64×64 synthetic video tensors.

\- Existing training frames are sampled every 10 original video frames.

\- Consecutive frames should be used for temporal VAE evaluation.

\- GPU memory and inference requirements must be checked.



8\. Pretrained VAE Compatibility Testing



Testing environment:



\- Platform: Google Colab

\- GPU: NVIDIA Tesla T4

\- GPU memory: 14.56 GB

\- PyTorch: 2.14.1+cu130

\- Diffusers: 0.43.0

\- VAE configuration version: 0.32.0.dev0

\- Precision: float16

\- CUDA: Available



Model loading:



\- Checkpoint: THUDM/CogVideoX-2b

\- VAE weights size: approximately 0.803 GB

\- Pretrained VAE loaded successfully on CUDA.



Test 1 – Four-frame encoder and decoder test



\- Input shape: (1, 3, 4, 64, 64)

\- Latent shape: (1, 16, 1, 8, 8)

\- Reconstructed shape: (1, 3, 1, 64, 64)

\- Result: Encoder and decoder executed successfully.



Test 2 – Five-frame encoder and decoder test



\- Input shape: (1, 3, 5, 64, 64)

\- Latent shape: (1, 16, 2, 8, 8)

\- Reconstructed shape: (1, 3, 8, 64, 64)

\- Finite output check: True

\- Result: Encoder and decoder executed successfully, but reconstructed temporal length differed from the input length.



9\. Testing Observations and Limitations



\- The pretrained VAE loaded successfully using the Tesla T4 GPU.

\- Both encoder and decoder accepted 64×64 synthetic video tensors.

\- Spatial compression from 64×64 to 8×8 was observed.

\- Temporal output length differed between input and reconstructed video in the five-frame test.

\- Reconstruction quality has not yet been evaluated using actual WorldForge video frames.

\- Full temporal reconstruction compatibility remains to be verified.

\- Synthetic input tests do not establish generalization to MineRL video data.



10\. Current Implementation Status



WorldForge currently uses a custom 2D Convolutional VAE with a 128-dimensional latent representation.



CogVideoX pretrained Video VAE has been successfully loaded and its encoder and decoder have been tested independently using synthetic video tensors.



However, it has not yet been integrated into the complete WorldForge training pipeline.



Further evaluation using actual MineRL video clips is required before full integration.



The existing custom VAE implementation remains unchanged.



11\. References



1\. Hugging Face Diffusers documentation:

&#x20;  https://huggingface.co/docs/diffusers/v0.41.0/en/api/models/autoencoderkl\_cogvideox

2\. CogVideoX research paper:

&#x20;  https://arxiv.org/abs/2408.06072

