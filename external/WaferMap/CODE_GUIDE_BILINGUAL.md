# WaferMap Code Guide (中英雙語)

## Scope / 範圍
This guide explains the most important code and functions in:
- `deform_conv.py`
- `layers_train.py`
- `trian_mutil_label.py`

本文件說明上述三個檔案中最重要的程式碼與函式用途。

## 1) `deform_conv.py`
### Purpose / 目的
- Implements TensorFlow ops for **deformable sampling** with bilinear interpolation.
- 實作變形卷積取樣所需的座標映射與雙線性插值。

### Key Functions / 重要函式
- `tf_flatten(a)`:
  - EN: Flatten tensor to 1D.
  - 中: 將張量攤平成一維。
- `tf_repeat(a, repeats)` / `tf_repeat_2d(a, repeats)`:
  - EN: Repeat utilities for index construction in TF graph.
  - 中: 用於 TF 圖中建立索引的重複工具函式。
- `tf_map_coordinates(input, coords)`:
  - EN: Single-map bilinear interpolation at floating-point coordinates.
  - 中: 對單張特徵圖進行浮點座標雙線性插值。
- `tf_batch_map_coordinates(input, coords)`:
  - EN: Batch version of coordinate sampling.
  - 中: 批次版本的座標取樣。
- `tf_batch_map_offsets(input, offsets)`:
  - EN: Core function: adds offsets to base grid and samples deformed values.
  - 中: 核心函式：將位移加到基礎網格後取樣，得到變形後特徵。

## 2) `layers_train.py`
### Purpose / 目的
- Defines `ConvOffset2D_train`, a Keras layer that **learns offsets** and applies deformable sampling.
- 定義 `ConvOffset2D_train`：學習位移並套用變形取樣的 Keras 層。

### Key Class / 重要類別
- `ConvOffset2D_train(Conv2D)`:
  - EN: Inherits Conv2D; output channels are `2*C` (dx, dy per channel).
  - 中: 繼承 Conv2D；輸出通道數為 `2*C`（每個通道對應一組 dx、dy）。

### Key Methods / 重要方法
- `call(x)`:
  - EN: Predict offsets -> reshape -> sample with `tf_batch_map_offsets` -> restore tensor layout.
  - 中: 預測位移 -> 轉換維度 -> 用 `tf_batch_map_offsets` 取樣 -> 還原原始張量佈局。
- `_to_bc_h_w_2`, `_to_bc_h_w`, `_to_b_h_w_c`:
  - EN: Shape conversion helpers for deformable sampler.
  - 中: 供變形取樣器使用的維度轉換工具。

## 3) `trian_mutil_label.py`
### Purpose / 目的
- Training script for mixed-type wafer defect multi-label classification.
- 混合缺陷 wafer map 的多標籤分類訓練腳本。

### Key Components / 重要元件
- `Train_mix`:
  - `build_model(...)`:
    - EN: Builds CNN backbone with deformable offset layers before conv blocks.
    - 中: 在各卷積區塊前加入變形位移層，建立分類模型。
  - `acc_myself(y_true, y_pre)`:
    - EN: Exact-match accuracy across all 8 labels per sample.
    - 中: 每筆樣本 8 維標籤需全部正確才算正確。
  - `start_train()`:
    - EN: Loads dataset, splits train/test, compiles and fits model.
    - 中: 載入資料、切分訓練與測試、編譯並訓練模型。
- `LossHistory`:
  - EN: Keras callback to cache and draw loss/accuracy curves.
  - 中: Keras callback，用來記錄並輸出 loss/accuracy 曲線。

## Data Flow Summary / 資料流程摘要
1. Input wafer map enters deformable offset layer.
2. Offset layer predicts coordinate offsets.
3. Bilinear sampler warps feature map using offsets.
4. Warped features go through CNN blocks and final sigmoid multi-label output.

1. 輸入 wafer map 先進入位移學習層。
2. 位移層預測座標偏移。
3. 雙線性取樣器依偏移進行特徵變形。
4. 變形後特徵進入 CNN 與 sigmoid 多標籤輸出。

## Notes / 備註
- This code is TensorFlow 1.x / Keras style and may require compatibility updates on modern environments.
- 此程式為 TensorFlow 1.x / Keras 舊版風格，在新環境可能需要相容性調整。
