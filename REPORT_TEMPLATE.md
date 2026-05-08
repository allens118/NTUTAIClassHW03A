# HW3_A GAN Report

## 1. Introduction
- Assignment: AI 2024 HW3_A GAN
- Dataset: MixedWM38
- Goal: Use GAN to generate wafer maps and improve class balance for defect-pattern learning.

## 2. Dataset
- Dataset source: https://github.com/Junliangwangdhu/WaferMap (downloaded from Kaggle mirror in README)
- Local data file used: `data/mixedwm38/Wafer_Map_Datasets.npz`
- Total samples used: 38,015
- Original data shape: `arr_0 = (38015, 52, 52)`, labels `arr_1 = (38015, 8)`
- Original class imbalance observation:
  The dataset is known to be imbalanced across normal, single-defect, and mixed-defect patterns. This is one core reason GAN augmentation is introduced in the assignment.

## 3. Method
### 3.1 GAN Architecture
- Generator: DCGAN-style transposed-convolution network
- Discriminator: DCGAN-style convolutional binary classifier
- Input latent dimension: 128
- Output image size: 64 x 64 grayscale

### 3.2 Training Setup
- Framework: PyTorch (CUDA)
- Epochs: 10
- Batch size: 128
- Learning rate: 0.0002
- Optimizer: Adam (`beta1=0.5`, `beta2=0.999`)
- Device: NVIDIA GeForce RTX 2060 (`cuda`)

### 3.3 Data Augmentation Strategy
- Trained GAN on real MixedWM38 wafer maps.
- Generated synthetic wafer maps from random latent vectors.
- Exported generated grid images as augmentation evidence.
- In a downstream task, generated samples can be oversampled for underrepresented classes.

## 4. Evaluation
### 4.1 Metric
- Primary metric: MSE
- Definition used in this project: Mean squared error between each generated sample and its nearest real sample in a reference real batch (`mse_to_nearest_real`).

### 4.2 Quantitative Results
- MSE (`mse_to_nearest_real`): **0.03344943202682771**
- Training loss trend summary:
  Generator and discriminator losses show adversarial fluctuation, but the training converges to visually plausible wafer-like patterns by later epochs.

### 4.3 Qualitative Results
- Real vs Generated wafer maps:
  See `outputs_formal_10e/real_grid.png` and `outputs_formal_10e/generated_grid.png`.
- Observed pattern realism:
  Generated samples show circular wafer boundary structure and defect-like local intensities.
- Failure cases:
  Some generated samples still show blur/artifacts and unstable local defect geometry.

## 5. Discussion
- What worked well:
  GPU training significantly reduced runtime and enabled longer training (10 epochs) with improved MSE.
- Main challenges:
  GAN training instability (oscillating G/D losses) and limited fidelity for complex mixed-defect structures.
- Potential improvements:
  1. Conditional GAN using label vector (`arr_1`) for class-controlled generation.
  2. WGAN-GP / spectral normalization for more stable training.
  3. Longer training and hyperparameter sweep (lr, batch size, latent_dim).
  4. Better evaluation metrics (FID/SSIM/PRD) in addition to MSE.

## 6. Conclusion
GAN can generate wafer-map-like synthetic images on MixedWM38 and provides a practical augmentation route for imbalanced defect datasets. With GPU and 10-epoch training, the model reached MSE 0.0334 and produced visually meaningful wafer patterns, though further stability and class-conditional control are recommended for production-quality augmentation.

## 7. Artifacts
- `outputs_formal_10e/loss_curve.png`
- `outputs_formal_10e/real_grid.png`
- `outputs_formal_10e/generated_grid.png`
- `outputs_formal_10e/metrics.json`
- `outputs_formal_10e/checkpoint_last.pt`
