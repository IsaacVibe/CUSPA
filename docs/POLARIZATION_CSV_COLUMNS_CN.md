# FRB 全偏振定标 CSV：偏振字段中文说明

本文只解释独立定标 CSV 中追加在 73 个 FASTcal 强度字段之后的偏振字段。每一行仍对应一个 `toa_split` 识别出的脉冲成分；`BurstNum` 已经承担偏振成分编号的作用，因此不另设 `pol_component`。

## 数值、单位和符号约定

- RM 及其误差的单位均为 `rad m^-2`，写入 CSV 时保留 2 位小数。
- `Lfrac_*`、`Lfrac_err_*`、`Vfrac_signed_*` 和 `Vfrac_err_*` 在内部计算时是 0–1 比例，写入 CSV 前乘以 100，单位为 `%`，并保留 2 位小数。例如内部线偏振度 `0.66732` 写为 `66.73`。
- `Vfrac_signed_*` 是有符号圆偏振度，而不是圆偏振绝对值。当前采用 pulsar/PSRCHIVE 的 Stokes V 符号，即定标相关量使用 `V=-2CI`。
- 线偏振和 RM 使用 `P=Q+iU`；生产映射固定执行一次 `Q -> -Q`，U 不翻转。
- `RM_err_low_*` 和 `RM_err_high_*` 表示相对中心值的下、上误差幅度。两者非负时读作 `RM (-RM_err_low, +RM_err_high)`；若出现负值，表示 MC 区间未包住原分辨率中心值，请复核，不要取绝对值当作有效误差。
- `PA_mean_*` 是在对应最佳 RM 去旋后，将脉冲窗口内 Q/U 相干积分所得的平均偏振位置角，范围为 `[-90, 90)` 度。参考波长是该方法所选有效通道的平均 `lambda^2`，不是无限频率。
- `PA_mean_err_*` 由 off-pulse Q/U 协方差传播到积分 Q/U 向量得到，属于统计误差；它不包含绝对馈源角零点误差等系统项。
- 缺失或失败的数值写为 `nan`，失败原因由运行日志判断。

## 五种频段后缀

同一脉冲分别使用五种有效频段测量 RM、平均 PA、线偏振度和圆偏振度：

| 后缀 | 频段定义 |
|---|---|
| `gauss` | 频谱高斯拟合得到的 W90 频段 |
| `CDF` | 频谱累计分布得到的 CDF-W90 频段 |
| `gauss_W50` | 频谱高斯拟合得到的 W50 频段 |
| `CDF_W50` | 频谱累计分布得到的 CDF-W50 频段 |
| `fullband` | 固定 1000–1500 MHz；实际计算仍剔除 RFI 和无效定标通道 |

## 公共偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_method` | 文本 | RM 测量算法名称。当前为时频分辨的相干去旋搜索：对每个候选 RM 去旋 Q/U，并最大化脉冲窗口内的相干线偏振；它不是逐通道 PA 直线拟合，也不是完整的 QU-fitting。 |
| `stokes_mapping` | 文本 | 原始相关量到生产 Stokes 的映射标识。当前值表示固定翻转 Q，并采用 pulsar 符号的 V；用于追溯符号处理是否只执行了一次。 |
| `RM_band_choice_min` | `rad m^-2` | 五种频段方法所得 RM 中的最小值。用于快速观察频段选择造成的结果分散，不是正式统计误差下界。 |
| `RM_band_choice_max` | `rad m^-2` | 五种频段方法所得 RM 中的最大值。用于快速观察频段选择造成的结果分散，不是正式统计误差上界。 |
| `RM_band_choice_span` | `rad m^-2` | `RM_band_choice_max - RM_band_choice_min`。量化五种频段定义之间的 RM 极差，不与 MC 误差合并。 |

## Gaussian-W90 偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_gauss` | `rad m^-2` | 使用高斯 W90 频段得到的最佳 RM。 |
| `RM_err_low_gauss` | `rad m^-2` | 高斯 W90 RM 的向下 MC 误差幅度（中心值减第 16 百分位）。 |
| `RM_err_high_gauss` | `rad m^-2` | 高斯 W90 RM 的向上 MC 误差幅度（第 84 百分位减中心值）。 |
| `Lfrac_gauss` | `%` | 高斯 W90 频段内的去偏置线偏振度 `L/I`。 |
| `Lfrac_err_gauss` | `%` | 高斯 W90 线偏振度的不确定度。 |
| `Vfrac_signed_gauss` | `%` | 高斯 W90 频段内的有符号圆偏振度 `V/I`。 |
| `Vfrac_err_gauss` | `%` | 高斯 W90 圆偏振度的不确定度。 |
| `PA_mean_gauss` | 度 | 高斯 W90 频段在最佳 RM 去旋后的平均 PA。 |
| `PA_mean_err_gauss` | 度 | 高斯 W90 平均 PA 的统计误差。 |

## CDF-W90 偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_CDF` | `rad m^-2` | 使用 CDF-W90 频段得到的最佳 RM。 |
| `RM_err_low_CDF` | `rad m^-2` | CDF-W90 RM 的向下 MC 误差幅度。 |
| `RM_err_high_CDF` | `rad m^-2` | CDF-W90 RM 的向上 MC 误差幅度。 |
| `Lfrac_CDF` | `%` | CDF-W90 频段内的去偏置线偏振度 `L/I`。 |
| `Lfrac_err_CDF` | `%` | CDF-W90 线偏振度的不确定度。 |
| `Vfrac_signed_CDF` | `%` | CDF-W90 频段内的有符号圆偏振度 `V/I`。 |
| `Vfrac_err_CDF` | `%` | CDF-W90 圆偏振度的不确定度。 |
| `PA_mean_CDF` | 度 | CDF-W90 频段在最佳 RM 去旋后的平均 PA。 |
| `PA_mean_err_CDF` | 度 | CDF-W90 平均 PA 的统计误差。 |

## Gaussian-W50 偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_gauss_W50` | `rad m^-2` | 使用高斯 W50 频段得到的最佳 RM。 |
| `RM_err_low_gauss_W50` | `rad m^-2` | 高斯 W50 RM 的向下 MC 误差幅度。 |
| `RM_err_high_gauss_W50` | `rad m^-2` | 高斯 W50 RM 的向上 MC 误差幅度。 |
| `Lfrac_gauss_W50` | `%` | 高斯 W50 频段内的去偏置线偏振度 `L/I`。 |
| `Lfrac_err_gauss_W50` | `%` | 高斯 W50 线偏振度的不确定度。 |
| `Vfrac_signed_gauss_W50` | `%` | 高斯 W50 频段内的有符号圆偏振度 `V/I`。 |
| `Vfrac_err_gauss_W50` | `%` | 高斯 W50 圆偏振度的不确定度。 |
| `PA_mean_gauss_W50` | 度 | 高斯 W50 频段在最佳 RM 去旋后的平均 PA。 |
| `PA_mean_err_gauss_W50` | 度 | 高斯 W50 平均 PA 的统计误差。 |

## CDF-W50 偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_CDF_W50` | `rad m^-2` | 使用 CDF-W50 频段得到的最佳 RM。 |
| `RM_err_low_CDF_W50` | `rad m^-2` | CDF-W50 RM 的向下 MC 误差幅度。 |
| `RM_err_high_CDF_W50` | `rad m^-2` | CDF-W50 RM 的向上 MC 误差幅度。 |
| `Lfrac_CDF_W50` | `%` | CDF-W50 频段内的去偏置线偏振度 `L/I`。 |
| `Lfrac_err_CDF_W50` | `%` | CDF-W50 线偏振度的不确定度。 |
| `Vfrac_signed_CDF_W50` | `%` | CDF-W50 频段内的有符号圆偏振度 `V/I`。 |
| `Vfrac_err_CDF_W50` | `%` | CDF-W50 圆偏振度的不确定度。 |
| `PA_mean_CDF_W50` | 度 | CDF-W50 频段在最佳 RM 去旋后的平均 PA。 |
| `PA_mean_err_CDF_W50` | 度 | CDF-W50 平均 PA 的统计误差。 |

## Fullband 偏振字段

| CSV 表头 | 类型/单位 | 中文说明 |
|---|---|---|
| `RM_fullband` | `rad m^-2` | 使用固定 1000–1500 MHz 频段得到的最佳 RM；RFI 和无效定标通道仍会被屏蔽。 |
| `RM_err_low_fullband` | `rad m^-2` | Fullband RM 的向下 MC 误差幅度。固定频段边界不参与 bootstrap，但 MC 仍包含 Q/U 噪声和脉冲时间窗口扰动。 |
| `RM_err_high_fullband` | `rad m^-2` | Fullband RM 的向上 MC 误差幅度。 |
| `Lfrac_fullband` | `%` | Fullband 内的去偏置线偏振度 `L/I`。 |
| `Lfrac_err_fullband` | `%` | Fullband 线偏振度的不确定度。 |
| `Vfrac_signed_fullband` | `%` | Fullband 内的有符号圆偏振度 `V/I`。 |
| `Vfrac_err_fullband` | `%` | Fullband 圆偏振度的不确定度。 |
| `PA_mean_fullband` | 度 | Fullband 在最佳 RM 去旋后的平均 PA。 |
| `PA_mean_err_fullband` | 度 | Fullband 平均 PA 的统计误差。 |

## 审查时建议重点确认

1. 是否保留 `RM_method` 和 `stokes_mapping` 两个追溯字段；它们不参与数值分析，但能防止 RM/Q/V 符号约定在批处理中混淆。
2. 是否保留 `RM_band_choice_min`、`RM_band_choice_max`、`RM_band_choice_span` 三列；三者用于描述频段选择敏感性，其中 `span` 可由前两列重算。
3. 是否希望把 `Lfrac_*` 和 `Vfrac_signed_*` 重命名为带百分号语义的名称，例如 `L_percent_*`、`V_percent_signed_*`。当前为兼容已确定的表头而保留原名，但数值单位已经是 `%`。
4. 是否需要把五种频段全部作为正式结果保留，或指定一种主结果、其余只用于系统误差比较。
