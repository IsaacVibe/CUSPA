# 系统架构、物理定标模型与工程防错设计

本文档面向评审专家与后续开发者，系统说明本项目的三层模块演进关系、核心天体物理定标链路以及面向 FAST 大数据文件的工程契约设计。

---

## 1. 三层目录的职责边界与复用关系

仓库保留了科研工作从“强度统计”演进到“全偏振绝对定标”的清晰边界，且通过内存适配器避免了代码分叉：

1. **`pipeline/`（核心单脉冲分析算法源）**
   * `SPanalysis_V2.py` 定义了经过 18,133 条爆发检验的 `Pulse` 类：`toa_split()`（基于高斯拟合与峰谷深度/时宽判据区分单成分 `S` 与复合成分 `C`）和 `cal_BW()`（联合高斯拟合与 CDF 百分位，含能量集中在高频端时的频谱反转检测及 Bootstrap 带宽误差估计）。
   * `SPcut.py`、`combine_fits3.py`、`multi_plot.py` 保留作为传统总强度 `.npy` 路线的历史对照。
2. **`cal/`（FAST 台站物理定标库）**
   * `FASTcal.py` 实现了 FAST 专用定标核心：大窝凼台站天顶角解算 `get_ZA()`（内置台站经纬度、海拔与历元转换）、9 标准频点（1050–1450 MHz）分段线性效率增益 `get_gain()`（基准增益 $G_0 = 25.6\ \mathrm{K/Jy}$，转折天顶角 $\mathrm{ZA}_0 = 26.4^\circ$），以及“爆发与噪声管注入重叠”场景下的整周期污染切除（`get_contaminated_period_mask`）和像素级 2D ON/OFF 掩膜定标（`FAST_cal_ND_OffOnly`）。
3. **`pol/`（生产级全偏振准全栈流水线）**
   * 通过 `FullPolIntensityPulse(SPANALYSIS.Pulse)` 适配器在内存中直接加载 `pipeline/SPanalysis_V2.py`，无需写出中间 `.npy` 即可复用完全一致的脉冲窗口与频段定义。
   * 新增完整的前置质检（`detect_noise_fits.py`、`view_noise_fits.py`）、大文件拼接与切片（`combine_fullpol_fits.py`、`SPcut_pol.py`）、偏振与 RM 引擎（`frb_rm_pipeline.py`、`frb_pol_flux_pipeline.py`）以及回归验证体系（`demo_synthetic.py`、`test_*.py`）。

---

## 2. 端到端物理定标与测量链路

### 2.1 数据解码与非环绕消色散（`SPcut_pol.py`）
* 读取 FAST 四偏振 `POL_TYPE = AABBCRCI` 二进制表，原地应用 `DAT_SCL` 与 `DAT_OFFS` 解码为物理相关量 $[AA, BB, \mathrm{Re}(AB^*), \mathrm{Im}(AB^*)]$，避免多 GiB 额外内存峰值。
* 采用色散常数 $K_{\mathrm{DM}} = 4.148808 \times 10^3\ \mathrm{s\cdot MHz^2\cdot pc^{-1}\cdot cm^3}$ 计算各通道延迟样点数，按真实前后填充区间切片，严格禁止循环卷绕（`dedispersion_wrap = False`）。
* RFI 屏蔽使用偏振平衡后的强度代理 $I_{\mathrm{proxy}} = (AA + s \cdot BB)/2$ 执行与 `FASTcal` 兼容的 FFT/阈值通道剔除，并将掩膜以 `NaN` 写入输出 `.npz`（同时保存完整 `metadata_json`）。

### 2.2 噪声管盲搜与仪器响应求解（`detect_noise_fits.py` → `prepare_calibration`）
* **盲搜阶段**：逐 SUBINT 流式生成全频带 + 4 个互不相交子带的稳健中值时间序列；经滑窗周期图与方波初搜后，在原生采样网格上对每个周期的上升沿与下降沿做局部差分精修，并施加以下硬判据过滤干扰：
  * 有效周期数 $\ge$ 阈值（默认 8 个周期）；
  * 至少 3 个子带各自达到最小阶跃信噪比（默认 $\mathrm{SNR} \ge 5$）；
  * 方波模型相对线性趋势与正弦模型的贝叶斯信息准则优势均满足 $\Delta\mathrm{BIC} \ge 10$；
  * 整数周期累积相位漂移与边缘散射均不超过 `0.02 cycles`。
* **响应求解阶段**：由折叠噪声管 ON/OFF 差分 $(\Delta AA, \Delta BB, \Delta CR, \Delta CI)$ 求解交叉相关相位 $\phi = \mathrm{atan2}(\Delta CI, \Delta CR)$ 与相干度 $\rho = \sqrt{\Delta CR^2 + \Delta CI^2} / \sqrt{\vert{}\Delta AA \cdot \Delta BB\vert{}}$，剔除相干度低于 `coherence_min`（默认 0.7）或超出 $T_{\mathrm{cal}}$ 覆盖范围的无效通道。
* **系统温度与增益**：
  $$T_{\mathrm{sys,OFF}}(\nu) = T_{\mathrm{cal}}(\nu)\,\frac{I_{\mathrm{OFF}}(\nu)}{I_{\mathrm{ON}}(\nu) - I_{\mathrm{OFF}}(\nu)},\qquad \mathrm{SEFD}(\nu, t) = \frac{T_{\mathrm{sys}}(\nu)}{G(\nu, \mathrm{ZA}(t))}$$
  其中噪声管与 $T_{\mathrm{sys}}$ 部分可缓存至 `noise_tcal_tsys_cache.npz` 复用，而增益 $G(\nu, \mathrm{ZA})$ 因天顶角随时间变化，在每个脉冲成分的实际到达时刻 `MJD` 动态计算。

### 2.3 生产偏振约定与相干 RM 测量
为彻底杜绝多模块衔接中的符号歧义，系统固定在仪器校正后**仅执行一次**仪器到天球映射：
$$Q_{\mathrm{sky}} = -Q_{\mathrm{inst}}, \qquad U_{\mathrm{sky}} = +2\,\mathrm{Re}(C'), \qquad V_{\mathrm{pulsar}} = -2\,\mathrm{Im}(C')$$

* **线性偏振与 RM**：遵循 IAU 约定 $P = Q + iU$，在候选 RM 网格上执行相干去旋 $\exp[-2i\,\mathrm{RM}(\lambda^2 - \lambda_0^2)]$，最大化脉冲窗口内的相干线偏振；报告中心值在**原生时频分辨率**下重新测量，不确定度通过降采样（默认 $8\times 8$）蒙特卡洛试验（生产默认 1000 次）给出第 16/84 百分位非对称误差。
* **位置角（PA）与圆偏振**：平均 PA 在最佳 RM 去旋后由相干积分的 $(Q, U)$ 求得，参考该频段有效通道的平均 $\lambda^2$，范围为 $[-90^\circ, 90^\circ)$；圆偏振采用 pulsar/PSRCHIVE 有符号约定，不取绝对值。
* **流量与能流量**：仅对 Stokes $I$ 进行绝对物理流量定标（CSV 统一以 `mJy` 和 `mJy·ms` 输出）；$Q, U, V$ 保持在统一偏振任意单位下计算偏振度（`L/I` 去偏置线偏振度与有符号 `V/I` 圆偏振度）。

---

## 3. 面向大规模批处理的工程防错契约

| 风险场景 | 传统脚本常见隐患 | 本项目的显式工程防错机制 |
|---|---|---|
| 跨 FITS 边界的色散延迟 | 静默循环卷绕导致低频脉冲错位污染 | `SPcut_pol.py` 预检读入边界并直接报错，提示前后缺失样点数，引导使用 `combine_fullpol_fits.py` |
| 大文件拼接中断或序错 | 留下半截损坏 FITS 或 `OFFS_SUB` 跳变 | 校验主头/列布局与文件名连续序号，写入 `.partial` 完成后 `os.replace` 原子替换，按实际写入行数重建连续 `OFFS_SUB` |
| 批处理配对错行 | 文件顺序与脉冲表错位难以察觉 | `discover_indexed_slices()` 在定标启动前强制执行 NPZ 与 5 列脉冲表的 1 对 1 校验（文件号 + 文件内 TOA + DM）并按时间排序 |
| 长任务中途异常 | 跑完几十个爆发后崩溃导致全部丢弃 | `append_fullpol_catalogue()` 逐切片增量落盘并强校验 123 列 CSV 表头一致性；单切片失败记入失败列表而不阻塞后续切片 |
| 异常爆发人工重调 | 临时改动污染正式日星表 | 提供独立的 `RUN_SINGLE_CORRECTION` 入口，图件与 `<stem>_corr.csv` 隔离输出至 `corrections/` |
| 无实测数据难以回归验证 | 修改代码后无法验证是否破坏定标精度 | `demo_synthetic.py` 与 `test_*.py` 注入确定性双脉冲与已知 RM（$-77\ \mathrm{rad\,m^{-2}}$），支持零数据快速回归 |