# r90 交付給硬體端的驗證資料（2026-12-01）

對應文件「r90 硬體驗證測試計畫」第 1、3、4 項。只用 validation（訓練集 `order[:5000]`）與校正圖（`order[5000:7048]`），沒有讀 test。

## 量化流程

軟體端凍結的 Q15 流程（`scripts/q15_plan_z.py` 的 ResNet34 路徑）：
- 分支內 CLE（k ≤ 8）
- activation 以 MSE 網格選截斷點
- 用 256 張圖做逐層 bias correction

另外，CONV 乘數在建模型時就改成 8 bit：`m8 = ((m + 64) >> 7) << 7`，和硬體 `quantization_v2.q15_to_m8` 相同。所以 bias correction 是在 8 bit 下做的。identity requant 和 head 維持 Q15。

## 檔案（`export/seed{0,1,2}/`）

| 檔案 | 內容 |
|---|---|
| `payload.pt.gz` | 已套用 CLE 的 checkpoint，gzip 壓縮；格式同硬體 repo `run_r90.py` 的 make_payload |
| `scales.csv` | 每層每個 output channel 的 `input_scale`、`weight_scale`、`output_scale`、`bias_int32`；浮點數用 repr 寫，可精確還原 |
| `graph.json` | `final_scale`（`--graph-final-scale`）、`logit_scale`（`--graph-logit-scale`）、`input_scale` |
| `golden_val_logits.npz` | validation 5000 張的 int8 logits、labels、影像 index |
| `golden_layers.npz` | 前 8 張 validation 圖：輸入 int8，以及 36 層 CONV requant 後、clamp 前的整數輸出 |

- `export/SHA256SUMS` 列出所有檔案的 sha256，包含未上傳的原始 `payload.pt`；解壓縮後即可核對。
- `export/SUMMARY.json` 是每個 seed 的摘要。

## 驗收數字（validation 正確數）

| seed | 正確數 | 準確率 |
|---:|---:|---:|
| 0 | 3752 / 5000 | 75.04% |
| 1 | 3722 / 5000 | 74.44% |
| 2 | 3739 / 5000 | 74.78% |

驗收要求：exporter 產生的 package 正確數要和上表相同，而且 `golden_layers.npz` 每層輸出與 logits 都要逐位元相同。

## 其他結果（`results.json`，`residual_and_m8_validation.py`）

**residual 主分支超出 ±127**
- 每個 seed 有 3,800–14,000 個值超出，不到全部的 0.0006%。
- 若直接用飽和後的值，validation 精度變化不超過 0.02pp。
- 已採用方案 A：Host 讀回 INT32 自己算，所以結果逐位元相同。

**8 bit 乘數（相對 Q15，validation）**
- 量化完成後才改成 8 bit：平均 +0.13pp。
- 建模型時就用 8 bit：平均 +0.15pp。

## 重現

在 repo 根目錄執行：

```
python3 runs/hw_verification_2026-12-01/export_for_hw.py
```
