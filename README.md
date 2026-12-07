# CUSPA: **C**alibration-**U**nified **S**ingle **P**ulse **A**nalysis

> **从 FAST GB 级全偏振 PSRFITS 出发，打通“噪声管盲搜 → 跨文件流式拼接 → 四偏振消色散切片 → 统一脉冲拆分与双方法带宽测量 → 仪器响应校正、相干 RM 搜索与物理流量定标 → 标准化星表与论文级检查图”的端到端科研工具。**

* **面向的科研痛点**：快速射电暴（FRB）单脉冲处理在传统实践中高度碎片化——消 RFI、噪声管相位排查、跨文件消色散、多成分拆分、窄带频谱边界界定、偏振符号约定与绝对流量误差传播往往分散在不同脚本中，导致跨观测时期统计口径不统一、偏振符号易发生隐性二次翻转、以及“爆发落入噪声管注入期”等极端场景难以自动化定标。
* **已验证的科学产出**：已直接支撑 **5 个重复 FRB 源、6 组 FAST 观测、18,133 条爆发记录**的频谱演化统计（*BPanalysis*，ApJS 草稿），以及新发现重复源 **FRB 20251229A** 的单脉冲绝对流量定标（详见 [两页科研成果展示 PDF](docs/showcase/showcase.pdf)）。
* **零观测数据 3 分钟可验收**：内置纯合成双脉冲联合定标演示（`pol/demo_synthetic.py`）与自动化回归测试套件（`pol/test_*.py`），无需下载 TB 级 FAST 原始档案即可完整跑通核心定标与 RM 恢复闭环。

---

## 一、准全栈流水线架构

```mermaid
flowchart LR
    A["FAST 原始 PSRFITS<br/>(AABBCRCI / 4-Pol)"] --> B["Stage 0: 噪声管盲搜与质检<br/>detect_noise_fits.py<br/>view_noise_fits.py"]
    A --> C["Stage 1: 跨边界流式拼接<br/>combine_fullpol_fits.py"]
    B --> D["噪声管全偏振折叠<br/>noise_fold_pol.py<br/>→ folded_noise.npz"]
    C --> E["Stage 2: 无环绕消色散切片<br/>SPcut_pol.py<br/>→ *_fullpol.npz"]
    A --> E
    D --> F["Stage 3: 仪器响应与 Tsys 求解<br/>prepare_calibration()<br/>+ Tcal / freq.dat / cache"]
    E --> G["Stage 4: 内存适配复用 SPanalysis_V2<br/>toa_split 成分拆分<br/>Gaussian + CDF (W90/W50) 带宽"]
    F --> H["Stage 5: 联合偏振、RM 与绝对流量定标<br/>frb_pol_flux_pipeline.py<br/>(ZA→Gain→SEFD / 相干 RM + MC)"]
    G --> H
    H --> I["科学交付产物<br/>123 列增量 CSV 星表<br/>偏振图 + 流量图 + 复核通道"]
```

更详尽的物理定标模型、防错契约与目录演进说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 二、已支撑的真实科研工作

| 科研项目 | 覆盖样本与数据规模 | 本项目承担的核心任务 | 代表性科学发现 / 可回查结果 |
|---|---|---|---|
| **BPanalysis**<br>（ApJS 草稿） | **5 个重复 FRB 源**<br>**6 组 FAST 数据**<br>**18,133 条**重新划分爆发（含 FRB 20240114A 的 12,033 条） | 使用统一脉冲划分（`toa_split`）与双方法频段算法（`cal_BW`）结合文献流量标尺，构建跨源、跨时期的统一时间–频率–能量参数表 | 追踪 FRB 20240114A 超 200 天观测跨度的爆发频率群体演化：早期低频段（1000–1095 MHz）占比约 **70%–80%**、高频段（1312–1500 MHz）≤ **10%**；MJD 60374 附近极活跃期高频段占比跃升至 **40%–50%** |
| **FRB 20251229A**<br>（新发现重复源） | 2026 年 1 月 6–9 日 FAST 观测<br>**10 条**最终选值成分测量 | 基于 FAST 噪声管响应、季节性 $T_{\mathrm{cal}}$ 与天顶角增益模型，逐成分输出峰值流量密度（mJy）、能流量（mJy·ms）及误差 | 可回查示例：2026-01-07 第 `0194` 号 FITS 内 `0.3150 s` 处成分，峰值流量密度 **$1303.1 \pm 139.0$ mJy**，能流量 **$1821.1 \pm 178.7$ mJy·ms**（高斯频段） |

> 查看可视化成果：[两页科研展示 PDF](docs/showcase/showcase.pdf) ｜ [LaTeX 源码](docs/showcase/main.tex) ｜ [图 1：脉冲切分示例（ApJS 草稿 Figure 1）](docs/showcase/figures/apjs-figure-1.pdf)。另附 [FRB 20251229A 流量图](docs/showcase/figures/single-pulse-flux.pdf)及其[绘图脚本](docs/showcase/plot_flux.py)。

**在 Trae 中编译**：以 `FRB_calibration/` 为工作区根目录，用 LaTeX Workshop 打开 `docs/showcase/main.tex`，选择构建配方 `Showcase: XeLaTeX (latexmk -cd)`；预览文件为同目录的 `main.pdf`。无需编辑工作区的绝对路径。也可以在项目根目录的终端运行下面一行，直接更新参赛版 `showcase.pdf`（需安装 `latexmk`、XeLaTeX、`ctex` 与 Fandol 字体）：

```bash
latexmk -cd -xelatex -halt-on-error -jobname=showcase docs/showcase/main.tex
```

---

## 三、核心工程与物理设计亮点

1. **无需先验周期的噪声管盲搜与抗干扰判别（`pol/detect_noise_fits.py`）**
   * 流式扫描 `YYYYMMDD` 观测目录，先做频域分块均值+中值抑 RFI，再经滑窗周期图与方波拟合、原生采样网格上升/下降沿精修确定整数周期与 ON 相位起点。
   * 通过 **4 个互不相交子带的一致性校验**、**$\Delta\mathrm{BIC}$ 模型选择**（显式排除线性基线漂移与正弦周期干扰）及 **Bootstrap 周期误差评估**，输出 `noise_inventory.csv`、`noise_segments.csv` 与四联诊断图。
2. **面向大型 FAST FITS 的低内存拼接与防环绕消色散（`pol/combine_fullpol_fits.py`、`pol/SPcut_pol.py`）**
   * 拼接工具按块流式拷贝、严格校验头信息与文件序号连续性，采用 `.partial` 原子落盘并重建连续 `OFFS_SUB`，防止大文件写半截损坏。
   * 全偏振切片原地解码 `DAT_SCL`/`DAT_OFFS` 节省数 GiB 内存，并取消循环卷绕消色散——窗口触及 FITS 边界时直接抛出可操作错误并提示前后缺失样点数。
3. **零临时文件复用已验证的单脉冲与窄带分析内核（`FullPolIntensityPulse`）**
   * 通过内存适配器直接复用 `pipeline/SPanalysis_V2.py` 的 `toa_split`（高斯拟合+谷深判据拆分单/复成分）与 `cal_BW`（Gaussian 与 CDF 双方法 W90/W50 频段 + 频段能量分布反转检测 + Bootstrap 带宽误差），确保新全偏振流水线与 1.8 万条历史统计样本保持完全一致的物理定义。
4. **防隐性符号翻转的显式偏振契约与五频段系统误差量化（`pol/frb_pol_flux_pipeline.py`）**
   * 噪声管校正差分增益与交叉相位后，仪器到天球映射**严格单次执行**：$Q_{\mathrm{sky}} = -Q_{\mathrm{inst}}$，$U_{\mathrm{sky}} = +2\,\mathrm{Re}(C')$，$V_{\mathrm{pulsar}} = -2\,\mathrm{Im}(C')$（IAU 线偏振 $P=Q+iU$ + pulsar/PSRCHIVE 圆偏振约定），并将 `RM_method` 与 `stokes_mapping` 写入星表溯源。
   * 同步输出 `gauss`、`CDF`、`gauss_W50`、`CDF_W50`、`fullband` 五种频段的 RM（原生分辨率测中心值 + 降采样 MC 估误差）、去偏置线偏振度、有符号圆偏振度与平均 PA，并自动汇总 `RM_band_choice_min/max/span` 量化频段选择带来的系统分散度。
5. **极端场景处理：爆发与噪声管注入期重叠的 2D 分态定标（`cal/FASTcal.py`）**
   * 既支持按色散跨度整周期切除受 FRB 污染的噪声管周期（`get_contaminated_period_mask`），又支持在消色散时频网格上构建像素级 ON/OFF 布尔掩膜与 2D `SEFD_map`，实现 ON/OFF 双态定标与 `Off-Only` 稳健模式。
6. **生产级批处理稳健性（`pol/frb_pol_flux_analysis.py` / `.ipynb`）**
   * 启动昂贵计算前先完成 NPZ 与 5 列脉冲表的 **1 对 1 强校验配对与时间排序**；支持 `noise_tcal_tsys_cache.npz` 缓存复用；每完成一个爆发即按 123 列 schema 校验并**增量追加 CSV**（断点不丢结果）；异常脉冲可在独立 `corrections/` 通道单独复核，不污染主星表。

---

## 四、快速验收（无需 FAST 原始数据）

环境要求：Python $\ge 3.10$（已在 Python 3.13 验证）。在项目根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. 运行合成双脉冲全流程演示（调用真实联合定标与画图入口）
python pol/demo_synthetic.py --output synthetic_demo

# 2. 运行合成数据自动化回归测试（覆盖噪声管盲搜、FITS 解码与已知 RM 恢复）
python -m unittest discover -s pol -p 'test_*.py'
```

**预期验收结果**：
* 打开 `synthetic_demo/synthetic_catalogue.csv` 与输出目录下的两张 PNG（偏振检查图、流量检查图）：应看到 **2 个识别出的脉冲成分**，两者的全频段测量 RM 均稳定恢复至注入真值 **$-77\ \mathrm{rad\,m^{-2}}$** 附近。
* 说明：演示使用模拟噪声管与恒定合成增益（$12.8\ \mathrm{K/Jy}$），用于验证端到端程序衔接与数值自洽，不代表真实天体流量。

---

## 五、使用真实 FAST 观测数据运行

### Step 0（可选）：排查噪声管注入区间与相位

当同次观测中噪声管注入文件、周期或起止区间不明确时，先执行盲搜与可视化核查：

```bash
python pol/detect_noise_fits.py /path/to/source_root --date 20260107
# 生成 noise_detection/noise_inventory.csv、noise_segments.csv 及诊断图
```

> 注：检测目录仅输出信号证据与诊断图，不会自动改写 `noise_fold_pol.py` 的相位参数；若存在跨文件消色散需求，先使用 `python pol/combine_fullpol_fits.py filelist.txt --check-only` 检查连续性后再执行拼接。

### Step 1：裁切四偏振切片并折叠噪声管

脉冲索引表 `pulse_YYYYMMDD.txt` 无表头，每行 5 列：`MJD,观测内TOA秒,FITS序号,文件内TOA秒,DM`（例如 `61047.30536699075,1243.7080,0194,0.3150,192.91`）。在日期目录运行：

```bash
# 按爆发执行：提取解码后的 AABBCRCI 四路消色散切片 (.npz)
python /path/to/project/pol/SPcut_pol.py -f science_0194.fits -t 0.3150 -dm 192.91 -w 20 -td 1 -fd 1

# 按同次观测的校准组执行一次：生成折叠噪声管 (.npz)
python /path/to/project/pol/noise_fold_pol.py diode.fits \
  --period-noise 0.201326592 --duration-noise 60 --duty-cycle 0.5 \
  -o combined_fullpol_noise_fold_IQUV.npz
```

### Step 2：执行联合偏振、RM 与流量定标

编辑 `pol/frb_pol_flux_analysis.py` 顶部的 `CONFIGURATION` 区块（填写源名、真实 J2000 RA/Dec、波束、日期、数据根目录、折叠噪声管、季节性 `Tcal` 与 `freq.dat`、`fast_params.json`、`obs_info.json` 及注入时长），随后从项目根目录运行：

```bash
python pol/frb_pol_flux_analysis.py
```

* **输出产物**：日期目录下生成 123 列星表 `FASTcal_fullpol_<源名>_<日期>.csv`（字段详解见 [docs/POLARIZATION_CSV_COLUMNS_CN.md](docs/POLARIZATION_CSV_COLUMNS_CN.md)），`fullpol_output/` 下生成 `calibration_Tcal_Tsys.png` 以及每个切片的偏振图（自上而下为 PA、I/L/V 轮廓、动态谱）与流量图。
* **交互式运行**：如需边看图边调试，安装 `requirements-extras.txt` 后在 `pol/` 目录打开 `frb_pol_flux_analysis.ipynb`（与 `.py` 驱动共享同一份配置）。
* **注意事项**：同一批目录重复运行会向现有 CSV 追加行（清空重跑请更换输出文件名）；若爆发与噪声管注入重叠，现有批处理入口按观测起点为相位零点建模，请先核实该假设。

---

## 六、仓库结构与模块分工

| 目录 / 模块 | 定位 | 核心脚本与职责 |
|---|---|---|
| `pol/` | **全偏振定标与测量主流水线** | `detect_noise_fits.py` / `view_noise_fits.py`（噪声管盲搜与检查）、`combine_fullpol_fits.py`（跨边界流式拼接）、`SPcut_pol.py`（四偏振无环绕切片）、`noise_fold_pol.py`（噪声管折叠）、`frb_rm_pipeline.py` & `frb_pol_flux_pipeline.py`（核心定标/RM/流量引擎）、`frb_pol_flux_analysis.py` / `.ipynb`（批处理与交互入口）、`pol_cal.py`（无噪声管理想接收机偏振模式）、`demo_synthetic.py` & `test_*.py`（合成演示与回归测试） |
| `cal/` | **FAST 强度定标库与极端场景算法** | `FASTcal.py`（$T_{\mathrm{sys}}$、FAST 大窝凼台站天顶角 `get_ZA`、9 频点分段增益 `get_gain`、爆发重叠噪声管的 2D ON/OFF 掩膜定标）、`SPanalysis_V2.py`、`DeRFI.py` |
| `pipeline/` | **单脉冲强度分析内核与历史参考** | `SPanalysis_V2.py`（被全偏振流水线内存复用的 `toa_split` 与 `cal_BW` 内核；含文献伪定标 `get_PubFlux`）、`SPcut.py`、`DeRFI.py`、`combine_fits3.py`、`multi_plot.py`（保留相对路径与历史对照） |
| `docs/` | **数据字典、架构文档与科研展示** | `ARCHITECTURE.md`（系统架构与物理定标文档）、`POLARIZATION_CSV_COLUMNS_CN.md`（123 列星表规范与偏振字段字典）、`showcase/`（两页展示 PDF、LaTeX 源码与复现脚本） |

---

## 七、人机协作分工与后续扩展方向

* **已落地的人机协作边界**：核心天体物理定义（脉冲拆分判据、Gaussian/CDF 有效频段定义、FAST 流量定标体系与科研样本筛选）由科研作者主导把关；AI 协助完成了四偏振切片工程化、全偏振定标模块衔接、内存/IO 防错设计及合成信号回归测试体系搭建。
* **面向下一阶段（AI for Science）的演进规划**：在当前确定性物理定标底座之上，进一步引入大模型与科学智能体能力——面向 FAST 重复暴数万级爆发样本，实现 **（1）自动审阅检查图与 123 列星表异常标志的智能质检 Agent**、**（2）复杂多成分脉冲形态与窄带漂移特征的自动归类**、以及 **（3）跨观测时期频谱–偏振–能量关联规律的辅助假设生成与文献比对**。
