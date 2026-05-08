# AI 2024 HW3_A: GAN on MixedWM38

## 作業來源
- 檔案：`HW3_A_GAN.pdf`
- 主題：`Generative Adversarial Networks (GAN)` on `MixedWM38`

## PDF 需求整理
1. Model Design
- 使用 `TensorFlow` 或 `PyTorch` 實作 GAN，產生 wafer map。

2. Data Augmentation
- 用 GAN 生成新 wafer map，平衡不同 defect pattern 的分佈。

3. Training
- 在 MixedWM38 上訓練，調整 `learning rate`、`batch size`、`epochs`。

4. Evaluation
- 以 `MSE` 當主要評估指標。
- 比較 GAN 生成 mixed-type defect patterns 的真實性表現。

5. Visualization
- 視覺化生成樣本與真實樣本比較。
- 繪製訓練 loss 曲線。

## Deliverables 對照
1. Code Implementation
- [ ] GAN 程式碼（含註解）

2. Report
- [ ] 報告：模型表現、MSE、挑戰與觀察

3. Visualizations
- [ ] loss curves
- [ ] generated vs real wafer maps

## 本專案檔案對應
- `train_gan.py`：GAN 訓練、產生影像、MSE 計算、loss 圖
- `requirements.txt`：執行依賴
- `RUN.md`：環境建立與執行流程
- `REPORT_TEMPLATE.md`：報告範本（可直接填寫）
