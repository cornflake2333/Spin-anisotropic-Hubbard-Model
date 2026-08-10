# 自旋各向异性扩展 Hubbard 模型 VMC：使用文档

## 1. 项目用途与适用范围

本项目用固定粒子数的变分蒙特卡洛（VMC）计算二维正方晶格上的自旋各向异性扩展 Hubbard 模型。实现包括：

- 具有 PBC/APBC 可选边界条件的正方晶格；
- 自旋与方向交叉各向异性的最近邻跃迁、次近邻跃迁 `t_prime`、排斥 Hubbard 相互作用 `U`、同自旋最近邻吸引 `V`；
- 数目投影的 Pfaffian 配对态，包含自旋单态 d 波和等自旋三重态 p 波；
- 密度 Jastrow 因子，以及有限 `U` 时的软 Gutzwiller 因子；
- 固定粒子数 Metropolis 采样、逐个 Fock 构型的 local energy；
- 随机重构（SR）变分优化，SR 线性方程由共轭梯度（CG）法求解；
- d/p 能隙、helical/chiral p 波结构的诊断；
- U–V 相图扫描、逐点检查点保存和相边界 d/p 多初态重优化。

本代码用于有限尺寸变分研究与方法验证。有限采样、有限系统尺寸和有限变分基都会影响相边界；因此相图中的标签是**该变分基内的数值诊断结果**，不应直接当作热力学极限中的严格相变结论。

## 2. 模型约定

哈密顿量采用

\[
H = H_{\mathrm{kin}} + U\sum_i n_{i\uparrow}n_{i\downarrow}
 - V\sum_{\langle ij\rangle,\sigma}n_{i\sigma}n_{j\sigma}
 - \mu\sum_{i,\sigma}n_{i\sigma}.
\]

其中正的 `U` 表示 onsite 排斥，正的 `V` 表示同自旋最近邻密度吸引。最近邻跃迁的自旋各向异性定义为

\[
t_{\uparrow x}=t,\qquad t_{\uparrow y}=\alpha t,
\]
\[
t_{\downarrow x}=\alpha t,\qquad t_{\downarrow y}=t.
\]

次近邻对角跃迁 `t_prime` 不区分自旋。跨越 APBC 边界的跃迁乘以 -1，相当于该方向插入反周期边界扭转。

### 固定粒子数与化学势

所有 VMC 主流程均在固定 `(N_up, N_down)` 的 Fock 空间中采样。因此物理哈密顿量中的 `--mu` 对同一粒子数扇区只产生常数能量位移，并**不会在一次固定 N 运行内改变填充数**。填充数由 `--n-up`、`--n-down`（或相图脚本的 `--doping`）控制。

`--bdg-mu` 是配对 Pfaffian/BdG 核中的**变分参数**，与物理哈密顿量的 `--mu` 不同；它会改变试探波函数，应保留在 SR 优化中。

## 3. 目录结构

```text
workspace/
├─ vmc_project/                 # 本项目源码与本文档
│  ├─ square_lattice.py          # 晶格、键和 PBC/APBC 相位
│  ├─ spin_anisotropic_hubbard.py# 哈密顿量与 Fock 跳迁
│  ├─ pfaffian_wavefunction.py   # d+p Pfaffian、Jastrow
│  ├─ gutzwiller_wavefunction.py # exp[-gD] 软 Gutzwiller 因子
│  ├─ metropolis_sampler.py      # 固定 N Metropolis 采样
│  ├─ local_energy.py            # local energy 求值
│  ├─ sr_optimizer.py            # SR 与 CG 求解器
│  ├─ pairing_phase.py           # d/p、helical/chiral 诊断
│  ├─ gutzwiller_vmc.py          # Gutzwiller VMC 优化封装
│  ├─ run_vmc.py                 # 通用单点 VMC 入口
│  ├─ run_gutzwiller_vmc.py      # 强耦合单点 Gutzwiller 入口
│  ├─ scan_uv_phase_diagram.py   # 旧版 Jastrow d+p 相图扫描
│  ├─ scan_uv_gutzwiller_multistart.py # 推荐的 Gutzwiller 相图扫描
│  └─ requirements-vmc.txt       # 依赖清单
└─ tests/                        # 自动化单元测试
```

下文所有命令均假定当前目录是 `workspace` 根目录。

## 4. 安装与环境检查

项目需要 Python 3.10 或更高版本，以及 NumPy 和 Matplotlib。

```powershell
python -m pip install -r vmc_project/requirements-vmc.txt
python -m unittest discover -s tests -t . -v
```

第二条命令应通过所有自动测试。若只想确认命令行参数是否可用：

```powershell
python vmc_project/run_vmc.py --help
python vmc_project/run_gutzwiller_vmc.py --help
python vmc_project/scan_uv_gutzwiller_multistart.py --help
```

## 5. 变分波函数

基本试探态是数目投影的 Pfaffian–Jastrow 波函数：

\[
\Psi(C)=\exp[J(C)]\operatorname{Pf}[F_C].
\]

有限 `U` 的 Gutzwiller 版本为

\[
\Psi_G(C)=\exp[-gD(C)]\exp[J(C)]\operatorname{Pf}[F_C],
\]

其中 `D(C)` 是构型 `C` 的双占据数。`g=0` 回到无 Gutzwiller 投影的状态；对排斥 Hubbard 模型，`g>0` 会抑制双占据，`g → ∞` 对应完全禁止双占据的极限。代码在更新后将被优化的 `g` 限制为非负。

配对核的主要参数为：

| 参数 | 含义 |
| --- | --- |
| `delta_d` | 最近邻自旋单态 d 波配对幅度 |
| `delta_px_up`, `delta_py_up` | 上自旋等自旋三重态 p 波分量 |
| `delta_px_down`, `delta_py_down` | 下自旋等自旋三重态 p 波分量 |
| `bdg_mu` | BdG/Pfaffian 核的变分化学势 |
| `jastrow_v_nn`, `jastrow_v_nnn` | 最近邻、次近邻密度 Jastrow 参数 |
| `gutzwiller_g` | onsite Gutzwiller 软投影强度 |

默认 p 波初态选择相反的上下自旋 chirality：`p_x + i p_y` 与 `p_x - i p_y`，即 helical p 波种子。优化允许这些实/虚分量在被激活的参数子空间内改变。

## 6. 最快的自检运行

`--quick` 会压低 SR 迭代次数、热化步数和采样数，只用于检查环境、输入参数和流程是否连通；不能用于可靠估计能量或判断相。

```powershell
python vmc_project/run_vmc.py --quick --output quick_vmc.json
python vmc_project/run_gutzwiller_vmc.py --quick --output quick_gutzwiller.json
python vmc_project/scan_uv_gutzwiller_multistart.py --quick --u-max 0.2 --v-max 0.1 --output-dir quick_uv
```

请检查控制台中的接受率、最终能量和 `results written to` 信息。通常接受率过低或接近 1 都意味着提议移动/采样设置需要进一步诊断；快速模式不应用于此类诊断的最终判断。

## 7. 单点 Pfaffian–Jastrow VMC

`run_vmc.py` 是通用的单点流程。默认晶格为 4×4，默认粒子数为 `N_up=N_down=4`，默认 `g=0`。虽然脚本可接受 `--gutzwiller-g`，其默认活动 SR 参数集不包含 `gutzwiller_g`；如需优化它，请明确加入 `--active` 列表，或直接使用下一节的强耦合入口。

一个典型例子：

```powershell
python vmc_project/run_vmc.py `
  --lx 4 --ly 4 --bc-x APBC --bc-y PBC `
  --n-up 4 --n-down 4 `
  --t 1.0 --alpha 0.8 --t-prime -0.2 --U 4.0 --V 0.6 `
  --iterations 8 --sr-samples 2000 `
  --final-samples 5000 --final-thermalization-sweeps 500 `
  --output results/single_point.json
```

若需要让这个入口同时优化 Gutzwiller 参数，显式指定完整活动集，例如：

```powershell
python vmc_project/run_vmc.py --gutzwiller-g 1.0 `
  --active delta_d_real delta_px_up_real delta_py_up_imag `
           delta_px_down_real delta_py_down_imag bdg_mu `
           jastrow_v_nn jastrow_v_nnn gutzwiller_g
```

### `run_vmc.py` 的常用选项

| 选项 | 默认值 | 作用 |
| --- | ---: | --- |
| `--lx`, `--ly` | 4, 4 | 晶格线性尺寸；每个均至少为 2 |
| `--bc-x`, `--bc-y` | APBC, PBC | x/y 方向边界条件，取 `PBC` 或 `APBC` |
| `--n-up`, `--n-down` | 4, 4 | 固定自旋粒子数；总粒子数须为偶数 |
| `--t`, `--alpha`, `--t-prime` | 1, 0.8, -0.2 | 动能参数 |
| `--U`, `--V`, `--mu` | 4, 1, 0 | 相互作用和物理化学势 |
| `--delta-*`, `--bdg-mu` | 见 `--help` | 初始配对态参数 |
| `--jastrow-v-nn`, `--jastrow-v-nnn` | 0.15, 0.05 | 初始 Jastrow 参数 |
| `--iterations` | 5 | SR 优化步数 |
| `--sr-samples` | 500 | 每个 SR 步用于估计协方差和梯度的样本数 |
| `--final-samples` | 1000 | 优化结束后的独立测量样本数 |
| `--seed` | 2026 | 随机数种子 |

## 8. 强耦合 Gutzwiller–Pfaffian VMC

`run_gutzwiller_vmc.py` 专用于有限 `U` 的 d+p Pfaffian–Jastrow–Gutzwiller 波函数。该入口默认 `g=1.5`，且 SR 默认活动集包含 `gutzwiller_g`，适合强耦合或需要显式抑制双占据的计算。

```powershell
python vmc_project/run_gutzwiller_vmc.py `
  --lx 4 --ly 4 --n-up 8 --n-down 8 `
  --U 6.0 --V 0.8 --gutzwiller-g 1.2 `
  --iterations 12 --sr-samples 3000 `
  --final-samples 10000 --output results/gutzwiller_U6_V08.json
```

建议先用多个不同的 d/p 初值重复运行，再比较独立末态测量的能量及其误差，而不是仅按一次 SR 轨迹末点决定基态。

## 9. 推荐的 U–V 相图流程

`scan_uv_gutzwiller_multistart.py` 是推荐入口。它扫描默认网格：

\[
U=0,0.2,\ldots,4.0,\qquad V=0,0.1,\ldots,1.0,
\]

共 21×11=231 个点。默认使用 5×4 晶格、`doping=0.2`、`N_up=N_down=8`，因而总电子数 16，空穴掺杂恰好为 0.2。

### 重要的 V=0 规则

对 `V=0` 的所有点，脚本会：

1. 将 p 波 Pfaffian 参数严格设为零；
2. 从 SR 活动参数列表移除全部 p 波坐标；
3. 仅在 d 波、Jastrow、`bdg_mu` 与 `gutzwiller_g` 子空间内优化。

因此，`V=0` 行的 `p_gap` 必须是 `0.0`。对 `V>0`，脚本使用完整 d+p+Jastrow+Gutzwiller 变分态。

### 启动、断点续算和仅重绘

正式扫描建议将输出写入新的目录：

```powershell
python vmc_project/scan_uv_gutzwiller_multistart.py `
  --output-dir uv_gutzwiller_run_01
```

被中断后，在**相同网格、相同参数约定**下恢复：

```powershell
python vmc_project/scan_uv_gutzwiller_multistart.py `
  --output-dir uv_gutzwiller_run_01 --resume
```

若 CSV 已完成，只重新生成 PNG/PDF：

```powershell
python vmc_project/scan_uv_gutzwiller_multistart.py `
  --output-dir uv_gutzwiller_run_01 --plot-only
```

不要对不同晶格、不同掺杂或不同网格复用同一个 `--resume` 输出目录，否则已有检查点与新运行的物理设置不再匹配。

### 相边界的多初态优化

初步扫描完成后，程序会选出以下 `V>0` 点：

- 相邻网格点的粗略 d/p 家族发生改变的点；
- d、p 能隙较为接近的混合点。

每个候选点会从三种初态分别优化：上一次优化得到的混合态、纯 d 初态、纯 p 初态。程序以三者独立末态采样的最低平均能量作为最终结果，并记录：

| 字段 | 含义 |
| --- | --- |
| `selection_source` | 获选的初态，`mixed_start`、`d_start` 或 `p_start` |
| `multistart_resolved` | 该点是否经过多初态比较 |
| `energy_margin` | 最低和次低候选能量的差 |
| `combined_standard_error` | 两个候选能量误差的平方和开方 |
| `selection_ambiguous` | 若能量差不大于联合误差则为 `True` |

`selection_ambiguous=True` 意味着当前采样精度不足以可靠地区分这两个变分极小值；应增加 `--boundary-final-samples` 和 SR 样本数后再判断，而不是把标签视为确定边界。

### 扫描参数

| 选项 | 默认值 | 含义 |
| --- | ---: | --- |
| `--u-min/max/step` | 0/4/0.2 | U 网格 |
| `--v-min/max/step` | 0/1/0.1 | V 网格 |
| `--iterations`, `--sr-samples` | 4, 300 | 初步扫描的 SR 设置 |
| `--final-samples` | 500 | 初步扫描的最终测量样本数 |
| `--boundary-iterations` | 6 | 边界候选点每个初态的 SR 步数 |
| `--boundary-sr-samples` | 600 | 边界优化每个 SR 步的样本数 |
| `--boundary-final-samples` | 1000 | 边界候选态的独立测量样本数 |
| `--[no-]boundary-multistart` | 开启 | 开关边界多初态阶段 |
| `--quick` | 关闭 | 将设置压低为流程自检规模 |

边界多初态阶段通常显著增加运行时间；正式相图建议先完成一个小网格或 `--quick` 自检，再进行完整扫描。

### 扫描输出

`--output-dir` 下会生成：

```text
uv_preliminary.csv          # 每个网格点初步优化后的检查点
uv_boundary_candidates.csv  # 边界点 d/p/混合三种初态的所有候选结果
uv_scan.csv                 # 最终选中的每个 U,V 点
uv_phase_diagram.png        # 相图 PNG
uv_phase_diagram.pdf        # 相图 PDF
uv_scan_config.json         # 晶格、模型、网格和采样配置记录
```

`uv_scan.csv` 中的关键列包括：

- `energy`、`energy_per_site`、`energy_standard_error`：最终独立测量能量及误差；
- `mean_double_occupancy`：每格平均双占据；
- `d_gap`、`p_gap`、`p_over_d_ratio`：d/p 配对幅度及相对强度；
- `dominant_phase`、`coexistence`：相标签；
- `p_structure`、`chirality_up`、`chirality_down`：p 波内部结构；
- `gutzwiller_g`、`jastrow_v_nn`、`jastrow_v_nnn`：优化后的关联因子参数。

旧版 [scan_uv_phase_diagram.py](scan_uv_phase_diagram.py) 保留用于没有 Gutzwiller 和边界多初态的 Jastrow d+p 扫描；新的物理结论应优先采用本节的推荐脚本。

## 10. d/p 相与 p 波结构的解读

程序定义

\[
\Delta_p^2 = \frac{|\Delta_{px,\uparrow}|^2+|\Delta_{py,\uparrow}|^2+
|\Delta_{px,\downarrow}|^2+|\Delta_{py,\downarrow}|^2}{4},
\qquad \Delta_d=|\Delta_d|.
\]

主要标签含义如下：

| 标签 | 判据概述 |
| --- | --- |
| `d-wave` | p 分量数值为零 |
| `p-wave` | d 分量数值为零 |
| `d-wave dominant` / `p-wave dominant` | 一方幅度较大，另一方不足共存阈值 |
| `... with ... coexistence` | 两个通道均存在，较小通道至少达到较大通道的 5% |
| `mixed p+d (balanced)` | d、p 幅度在 10% 相对平衡阈值内 |
| `normal/no-pairing` | 两个通道都近似为零 |

p 波 chirality 使用归一化量

\[
\chi_\sigma = \frac{2\operatorname{Im}(\Delta_{px,\sigma}^*\Delta_{py,\sigma})}
{|\Delta_{px,\sigma}|^2+|\Delta_{py,\sigma}|^2}.
\]

若两个自旋扇区均有明显 chirality 且符号相反，输出为 helical p-wave；符号相同则为 chiral p-wave。请注意：这只是从**变分配对参数**得到的分类，不等同于已经计算了拓扑不变量、边界态或完整动力学响应函数。

## 11. SR 与采样参数建议

SR 解的是变分参数导数协方差矩阵对应的线性方程。实际计算中最重要的参数是：

| 选项 | 建议 |
| --- | --- |
| `--sr-samples` | 参数越多、涨落越大时越应提高；先用 500–1000 试跑，再提高到数千 |
| `--final-samples` | 用于最后能量比较；相边界比较建议显著大于初步扫描值 |
| `--diagonal-shift` | SR 病态或 CG 不稳定时增大，例如从 `1e-2` 到 `3e-2` 或 `1e-1` |
| `--learning-rate` | 能量震荡、参数反复撞到上限时减小 |
| `--max-update-norm` | 保留有限上限以避免单步跳出稳定变分区域 |
| `--seed` | 不同种子重复运行，用以估计蒙特卡洛与局部极小值不确定性 |

能量误差目前是样本均值的标准误近似，并未实施自相关时间的 binning 修正。若马尔可夫链相关性很强，应增加样本间的 `--sweeps-between-samples`，或在后处理中做 blocking/binning 分析。

## 12. 常见问题

### 12.1 `doping=0.2` 为什么推荐 5×4 而不是 4×4？

对于自旋平衡的 Pfaffian 扇区，总粒子数需为偶数。4×4 上 20% 空穴掺杂对应 12.8 个电子，无法严格实现；最近的平衡偶数粒子数为 12，对应有效掺杂 0.25。5×4 上有 20 个格点，16 个电子正好对应 0.2 掺杂，并可取 `N_up=N_down=8`。

### 12.2 报错 “requires exact balanced canonical doping”

这是新版 Gutzwiller 多初态扫描的有意限制。请修改晶格或掺杂，使 `(1-doping) * Lx * Ly` 是可分成相等自旋数的偶整数；例如使用 `--lx 5 --ly 4 --doping 0.2`。

### 12.3 `V=0` 时为什么 p 波初值不生效？

这是设计要求：推荐扫描在 `V=0` 明确使用 d-only Pfaffian 基底，并且 p 波坐标不参加 SR。请查看输出的 `p_gap`，它应为零。

### 12.4 如何提高相边界可信度？

提高边界阶段的 `--boundary-sr-samples`、`--boundary-final-samples` 和 `--boundary-iterations`，并用不同 `--seed` 重复扫描。对 `selection_ambiguous=True` 的点，不能只依据单个颜色块判定相界；应报告能量差与联合误差。

### 12.5 为什么 `--mu` 没有改变粒子数？

因为当前 Metropolis 采样固定 `N_up`、`N_down`。请改变粒子数参数或掺杂参数；若要研究巨正则压缩率，需要实现允许粒子数变化的采样和相应的数目非投影波函数，这不在当前主流程范围内。

### 12.6 输出中能量有很小的虚部是否正常？

理论上物理能量应为实数。Pfaffian 复数算术和有限采样可留下极小虚部；若虚部接近统计误差或实部的可观比例，应停止解读结果，并检查配对核反对称性、边界相位和 local-energy 实现。

## 13. 可复现实践

每次正式计算建议：

1. 为每组物理参数使用单独的输出目录；
2. 保存终端命令、`uv_scan_config.json` 与随机种子；
3. 保留 `uv_preliminary.csv` 和 `uv_boundary_candidates.csv`，不要只保留相图；
4. 对关键相界至少以多个种子重跑，并报告能量差、误差和多初态选择结果；
5. 扩大晶格或改变边界扭转后检查有限尺寸稳定性。

运行参数的完整权威列表始终以 `--help` 输出为准，因为脚本版本更新后默认值可能变化。
