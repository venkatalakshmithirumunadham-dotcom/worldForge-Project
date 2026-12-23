Pretrained Video VAE Research – CogVideoX



1\. Objective



Explore a suitable pretrained Video Variational Autoencoder (VAE) for the WorldForge action-conditioned generative world model.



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

\- Spatial compression: 8×8

\- Encoder: 3D convolutional encoder

\- Decoder: 3D convolutional decoder



4\. Input and Output Requirements



Input:



\- RGB video clips.

\- Video data represented with batch, channel, frame, height and width dimensions.

\- Preprocessing and normalization must follow the pretrained model requirements.



Encoder output:



\- Compressed spatiotemporal latent representations.

\- Latent distribution containing mean and variance information.



Decoder output:



\- Reconstructed video frames.



5\. Loading the Pretrained Model



Official Diffusers example:



import torch

from diffusers import AutoencoderKLCogVideoX



vae = AutoencoderKLCogVideoX.from\_pretrained(

&#x20;   "THUDM/CogVideoX-2b",

&#x20;   subfolder="vae",

&#x20;   dtype=torch.float16

).to("cuda")



6\. Relevance to WorldForge



WorldForge uses MineRL video data with associated keyboard actions.



A pretrained 3D VAE is relevant because it can encode spatial and temporal video information into a compressed latent representation.



These representations may be used by a downstream action-conditioned world model.



7\. Compatibility Considerations



\- Existing WorldForge preprocessed frames have 64×64 resolution.

\- CogVideoX model configuration documents a default sample resolution of 480×720.

\- Compatibility with the existing 64×64 data must be tested.

\- Existing training frames are sampled every 10 original video frames.

\- Consecutive frames should be used for temporal VAE evaluation.

\- GPU memory and inference requirements must be checked.



8\. Current Implementation Status



WorldForge currently uses a custom 2D Convolutional VAE with a 128-dimensional latent representation.



CogVideoX is a researched pretrained Video VAE candidate.



It has not yet been integrated or evaluated in the WorldForge pipeline.



9\. References



1\. Hugging Face Diffusers documentation:

&#x20;  https://huggingface.co/docs/diffusers/v0.41.0/en/api/models/autoencoderkl\_cogvideox



2\. CogVideoX research paper:

&#x20;  https://arxiv.org/abs/2408.06072

