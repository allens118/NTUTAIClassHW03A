# 執行說明（HW3_A GAN）

## 1) 建立與啟用環境
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

## 2) 安裝套件
```powershell
py -m pip install -r requirements.txt
```

## 3) 準備資料
請將 MixedWM38 資料放在 `data/` 底下，常見結構如下（擇一）：

- 結構 A（建議）
```text
data/
  class_a/
    img1.png
    img2.png
  class_b/
    img3.png
```

- 結構 B（平面）
```text
data/
  img1.png
  img2.png
```

程式會遞迴讀取 `png/jpg/jpeg/bmp/npy`。

## 4) 訓練 GAN
```powershell
py train_gan.py --data_dir data --epochs 50 --batch_size 64 --latent_dim 128 --img_size 64
```

## 5) 主要輸出
執行後會在 `outputs/` 產生：
- `loss_curve.png`：Generator/Discriminator loss
- `generated_grid.png`：生成影像拼圖
- `real_grid.png`：真實影像拼圖
- `metrics.json`：包含 `mse_to_nearest_real`
- `checkpoint_last.pt`：模型權重

## 6) 常用參數
- `--lr`：學習率（預設 `0.0002`）
- `--beta1`：Adam beta1（預設 `0.5`）
- `--epochs`：訓練回合數
- `--batch_size`：batch size
- `--num_workers`：資料載入 worker

## 7) 作業對應
- Model Design：`Generator` / `Discriminator`（DCGAN 風格）
- Data Augmentation：`outputs/generated_*.png` 可做增量資料
- Training：CLI 可調整超參數
- Evaluation：`mse_to_nearest_real`
- Visualization：`loss_curve.png`、real/generated grid
