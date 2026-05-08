# NTUT AI Class HW03A - GAN on MixedWM38

This repository contains the implementation and deliverables for **AI 2024 HW3_A**:
- Topic: Generative Adversarial Networks (GAN)
- Dataset: MixedWM38 wafer defect dataset

## Project Files
- `train_gan.py`: GAN training script (PyTorch, supports MixedWM38 `.npz`)
- `requirements.txt`: Python dependencies
- `RUN.md`: execution instructions
- `HW3_A_GAN_REQUIREMENTS.md`: assignment requirement mapping
- `REPORT_TEMPLATE.md`: final report (filled version)
- `HW3_A_GAN.pdf`: assignment PDF

## Formal Training Artifacts (GPU, 10 epochs)
Located in `outputs_formal_10e/`:
- `loss_curve.png`
- `real_grid.png`
- `generated_grid.png`
- `metrics.json`
- `checkpoint_last.pt` (ignored by `.gitignore` in this repo version)

## Key Result
From `outputs_formal_10e/metrics.json`:
- `mse_to_nearest_real`: `0.03344943202682771`
- `epochs`: `10`
- `batch_size`: `128`
- `device`: `cuda`
- `num_samples`: `38015`

## Quick Start
```powershell
py -m pip install -r requirements.txt
py train_gan.py --data_dir data/mixedwm38 --epochs 10 --batch_size 128 --latent_dim 128 --img_size 64 --output_dir outputs_formal_10e
```

## Notes
- The official MixedWM38 data file used during training is `Wafer_Map_Datasets.npz`.
- `train_gan.py` includes a non-interactive matplotlib backend (`Agg`) for headless execution.
