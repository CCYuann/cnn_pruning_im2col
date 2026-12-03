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

## 純移位 requant（pot，V1c）版本（2026-12-03 補）

硬體 `main` 預設已改成 `QUANT_MULTIPLIER_BITS=0`（`docs/POT_REQUANT_PLAN.md`）。這一版把 V1c 放進上面的軟體流程：CLE + MSE scale → V1c → bias correction（在 V1c 之後重做）。identity requant 和 head 維持 Q15。

V1c 依 `POT_REQUANT_PLAN.md` 第 2 節獨立實作（`pot_v1c_validation.py`）。每一層都和硬體 repo 的 `quantization_pot.derive_static_layer` 對同一組浮點輸入比對，權重、n、bias_pot 完全相同（bias correction 之前）。rounding 照硬體定義：offset 2^(n-1) 加進 bias，再做 floor 右移。

### 檔案（`export_pot/seed{0,1,2}/`）

`payload.pt.gz` 與 `graph.json` 沿用 `export/`，CLE 後的權重與 activation scale 相同。

| 檔案 | 內容 |
|---|---|
| `scales_pot.csv` | layer、bn、output_channel、input_scale、weight_scale（s_w'）、output_scale、right_shift（n）、bias_q、bias_pot、dead |
| `golden_val_logits_pot.npz` | validation 5000 張的 int8 logits、labels、影像 index |
| `golden_layers_pot.npz` | 前 8 張 validation 圖：輸入 int8，以及 36 層 CONV 在 `(acc + bias_pot) >>> n` 之後、clamp 之前的輸出 |

**注意：** bias_pot 含 bias correction，不能從浮點 bias 重新推導，exporter 要直接用 `scales_pot.csv` 的 `bias_pot`。權重與 n 可以從 payload 和 scale 重新推導，結果會相同。

### 驗收數字（validation 正確數）

| seed | pot | m8（上表） |
|---:|---:|---:|
| 0 | 3750（75.00%） | 3752 |
| 1 | 3732（74.64%） | 3722 |
| 2 | 3743（74.86%） | 3739 |

- 每個 seed 8,512 個 channel：42～43 個死通道，其餘 n 在 4..23，沒有 n < 0。
- acc + bias_pot 最多 23 bit（含正負號）。
- 明細見 `export_pot/SUMMARY.json`。

### 閉環測試圖片（第 4 項）

- m8：`closed_loop_images.json`
- pot：`closed_loop_images_pot.json`

每個 seed 32 張：12 張 residual 飽和案例、8 張 logit 平手、4 張最大 requant 值、8 張隨機。挑選規則相同，只是依各自的整數模型挑。

### 重現

```
python3 runs/hw_verification_2026-12-01/pot_v1c_validation.py      # 需要硬體 repo scripts/quantization_pot.py（檔內 HW_SCRIPTS 路徑）
python3 runs/hw_verification_2026-12-01/closed_loop_images_pot.py
```
