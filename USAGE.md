# 自旋各向异性 Hubbard 模型 VMC：完整使用文档

本文档对应 `vmc_project` 当前代码，面向 Windows PowerShell 用户；Linux/macOS 用户只需将路径分隔符和续行符改为本平台写法。所有示例默认从工作区根目录运行：

```text
C:\Users\Lenovo\workspace
```

## 1. 项目介绍

本项目研究二维正方晶格上的自旋各向异性 Hubbard/扩展 Hubbard 模型。计算采用有限尺寸、固定粒子数的变分蒙特卡洛方法，主要目标是比较 onsite s 波、自旋单态 d 波和等自旋三重态 p 波配对，并计算能量、实空间关联、有效配对动量分布、有限尺寸结构因子和 U–V 相图。

项目包括以下能力：

- 构造带 PBC/APBC 边界相位的正方晶格；
- 构造自旋与方向交叉各向异性的动能矩阵；
- 支持 onsite `U`、同自旋最近邻吸引 `V` 和次近邻跃迁 `t_prime`；
- 构造数目投影的 s+p+d Pfaffian 配对态；
- 叠加密度 Jastrow 和可选软 Gutzwiller 因子；
- 用固定 `N_up,N_down` 的 Metropolis 链采样；
- 对每个采样 Fock 构型计算 local energy；
- 用随机重构（SR）优化变分参数，并用共轭梯度（CG）求解 SR 方程；
- 计算完整四点关联、Wick 背景和 vertex-subtracted 有效关联；
- 计算有效配对动量分布、配对结构因子和有限尺寸序参量；
- 扫描 U–V 网格，并在相边界进行 d/p/混合多初态能量比较。

这是一套研究型参考实现。当前 Pfaffian 比值通过重新计算受限 Pfaffian 获得，没有实现低秩 Pfaffian 快速更新，因此 10×10 以上的高统计量运行可能很慢。动态响应函数、解析延拓、拓扑不变量和热力学极限外推不是自动主流程的一部分。

## 2. 物理模型与符号约定

代码实现的哈密顿量为

\[
\begin{aligned}
H={}&-\sum_i\big[t\,c^\dagger_{i\uparrow}c_{i+\hat x,\uparrow}
+\alpha t\,c^\dagger_{i\uparrow}c_{i+\hat y,\uparrow}\\
&+\alpha t\,c^\dagger_{i\downarrow}c_{i+\hat x,\downarrow}
+t\,c^\dagger_{i\downarrow}c_{i+\hat y,\downarrow}+\mathrm{h.c.}\big]\\
&-t'\sum_{\langle\!\langle ij\rangle\!\rangle,\sigma}
\eta_{ij}(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})\\
&+U\sum_i n_{i\uparrow}n_{i\downarrow}
-V\sum_{\langle ij\rangle,\sigma}n_{i\sigma}n_{j\sigma}
-\mu\sum_{i,\sigma}n_{i\sigma}.
\end{aligned}
\]

必须注意以下符号：

- `U > 0` 表示 onsite 排斥，`U < 0` 表示 onsite 吸引。
- 如果文字中说“吸引势大小为 1.5”，命令中应写 `--U -1.5`。
- 因为哈密顿量中是 `-V`，所以 `V > 0` 表示同自旋最近邻吸引。
- 非扩展 Hubbard 模型是 `t_prime=0` 且 `V=0`，但保留最近邻跃迁和 onsite `U`。
- `alpha=1` 恢复自旋无关的各向同性最近邻跃迁；`alpha<1` 产生交叉型准一维倾向。
- APBC 跨边界跃迁乘以 `-1`；PBC 跨边界跃迁乘以 `+1`。

### 2.1 粒子数、填充和掺杂

主 VMC 流程固定 `N_up` 和 `N_down`：

\[
n=\frac{N_\uparrow+N_\downarrow}{L_xL_y},\qquad
\delta=1-n.
\]

例如 10×10、空穴掺杂 0.2、自旋平衡时：

```text
N_up = 40, N_down = 40, n = 0.8, delta = 0.2
```

固定粒子数下，物理 `--mu` 只增加常数 `-mu*(N_up+N_down)`，不会改变一次运行的填充。要改变填充，必须修改 `--n-up` 和 `--n-down`。`--bdg-mu` 则是辅助 BdG/Pfaffian 核中的变分化学势，会改变波函数，通常应参加 SR 优化。

纯 Pfaffian 态要求总粒子数为偶数。目标掺杂若不能对应整数且自旋平衡的粒子数，需要改变晶格尺寸或接受最接近的可实现掺杂。

## 3. 变分波函数

基本波函数为数目投影的 Pfaffian-Jastrow 态：

\[
\Psi(C)=\operatorname{Pf}[F_C]
\exp\left[-\frac12\sum_{i\ne j}v_{ij}(n_i-n_0)(n_j-n_0)\right].
\]

配对核包含：

- `delta_s`：onsite 上下自旋单态 s 波；
- `delta_d`：最近邻 \(d_{x^2-y^2}\) 单态，x/y 键符号相反；
- `delta_px_up`, `delta_py_up`：上自旋等自旋三重态；
- `delta_px_down`, `delta_py_down`：下自旋等自旋三重态；
- `bdg_mu`：生成长程 Thouless/Pfaffian 核的变分化学势；
- `jastrow_v_nn`, `jastrow_v_nnn`：最近邻和次近邻密度 Jastrow 参数。

Gutzwiller 版本再乘以

\[
\exp[-gD(C)],\qquad D(C)=\sum_i n_{i\uparrow}n_{i\downarrow}.
\]

其中 `gutzwiller_g=0` 回到无 Gutzwiller 的状态。对排斥 `U`，正的 `g` 抑制双占据；对 onsite 吸引模型通常不应机械地加入正 `g`，因为它会压制物理上受吸引增强的 doublon。

### 3.1 helical/chiral 初态

命令行用 `--delta-py-up-imag` 和 `--delta-py-down-imag` 指定 pᵧ 的虚部。常用 helical 种子是：

```text
up:   px + i py
down: px - i py
```

即两个自旋扇区 chirality 相反。输出中的 `p_structure` 仅由优化后的变分参数判定；它不等同于已经证明了拓扑边界态或动力学响应中的 helical/chiral 特征。

## 4. 项目目录

```text
workspace/
├─ vmc_project/
│  ├─ square_lattice.py                 # 晶格、键、PBC/APBC 相位
│  ├─ spin_anisotropic_hubbard.py       # 哈密顿量与 Fock 跃迁
│  ├─ pfaffian_wavefunction.py          # s+p+d Pfaffian 与 Jastrow
│  ├─ gutzwiller_wavefunction.py        # 软 Gutzwiller 因子
│  ├─ metropolis_sampler.py             # 固定粒子数 Metropolis
│  ├─ local_energy.py                   # local energy 与固定扇区遍历
│  ├─ sr_optimizer.py                   # SR、有限差分导数与 CG
│  ├─ pairing_phase.py                  # s/d/p 幅度和 p chirality 分类
│  ├─ run_vmc.py                        # 通用单点入口
│  ├─ run_gutzwiller_vmc.py             # 强耦合 d+p Gutzwiller 入口
│  ├─ build_finite_size_hamiltonians.py # 多尺寸一体矩阵构建
│  ├─ calculate_sp_pair_correlations.py # 推荐的 s/px/py 有效关联
│  ├─ calculate_p_wave_correlation.py   # 旧版完整 p 波等时关联
│  ├─ calculate_effective_pair_momentum.py
│  ├─ measure_finite_size_pairing.py
│  ├─ scan_uv_phase_diagram.py
│  ├─ scan_uv_gutzwiller_multistart.py
│  └─ requirements-vmc.txt
└─ tests/                               # 自动测试与小系统验证
```

## 5. 安装

### 5.1 创建环境

PowerShell：

```powershell
Set-Location C:\Users\Lenovo\workspace
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r vmc_project\requirements-vmc.txt
```

如果 PowerShell 阻止激活脚本，可只对当前窗口临时放行：

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

若 `python` 不可识别，尝试 `py -3`，或使用 Python 安装目录下 `python.exe` 的完整路径。

核心计算需要 NumPy。Matplotlib 用于 PNG/PDF 绘图；`calculate_sp_pair_correlations.py` 在 Matplotlib 不可用时会自动生成 SVG。有效动量分布的无 Matplotlib 后备绘图需要 Pillow：

```powershell
python -m pip install pillow
```

### 5.2 检查环境

```powershell
python --version
python -c "import numpy; print('NumPy', numpy.__version__)"
python -c "import matplotlib; print('Matplotlib', matplotlib.__version__)"
```

### 5.3 运行测试

测试模块按源码目录中的顶层导入方式组织，因此推荐从 `vmc_project` 目录运行发现：

```powershell
Push-Location vmc_project
python -m unittest discover -s ..\tests -p "test_*.py" -v
Pop-Location
```

输出应以 `OK` 结束。没有 Matplotlib 时，绘图测试可能显示 `skipped`，不影响核心数值测试。

## 6. 总体工作流

```mermaid
flowchart TD
    A["输入 Lx, Ly, 边界, N_up, N_down, t, alpha, t', U, V"] --> B["构造晶格与自旋分辨哈密顿量"]
    B --> C["构造 s+p+d Pfaffian + Jastrow (+ Gutzwiller)"]
    C --> D["固定粒子数 Metropolis 热化与采样"]
    D --> E["逐构型计算 local energy 与对数导数"]
    E --> F["构造 SR 协方差矩阵和能量梯度"]
    F --> G["CG 求解 SR 方程并限制更新步长"]
    G --> H{"达到迭代数或收敛?"}
    H -- "否" --> D
    H -- "是" --> I["最终独立采样并保存优化 JSON"]
    I --> J["s/p 实空间关联"]
    I --> K["有效配对动量分布"]
    I --> L["多尺寸结构因子/序参量"]
    I --> M["U-V 扫描与相分类"]
```

local energy 定义为

\[
E_{\mathrm{loc}}(C)=\frac{(H\Psi)(C)}{\Psi(C)}
=E_{\mathrm{diag}}(C)+\sum_{C'}H_{CC'}\frac{\Psi(C')}{\Psi(C)}.
\]

主流程只在 Metropolis 采样到的构型上求值。`LocalEnergyEvaluator.iter_fixed_sector_energies` 可以遍历小系统固定粒子数 Fock 空间，但默认阻止超过 1,000,000 个构型的误操作。

## 7. 三分钟自检

`--quick` 只检查流程是否能运行，不应用于相判定：

```powershell
python vmc_project\run_vmc.py `
  --quick `
  --output results\quick_vmc.json
```

成功时控制台应出现：

- `CG ... converged`；
- 最终能量和接受率；
- `results written to: ...`。

只输入脚本文件名不会自动启动；必须在终端中用 Python 解释器运行。PowerShell 续行符是反引号 `` ` ``，它必须是该行最后一个字符，后面不能有空格。

## 8. 构建多尺寸哈密顿量

默认构建 8×8、12×12、16×16、20×20：

```powershell
python vmc_project\build_finite_size_hamiltonians.py `
  --sizes 8 12 16 20 `
  --bc-x APBC --bc-y PBC `
  --t 1 --alpha 0.5 --t-prime -0.2 `
  --U 3 --V 0.3 `
  --output-dir results\hamiltonians
```

非扩展 Hubbard 模型：

```powershell
python vmc_project\build_finite_size_hamiltonians.py `
  --sizes 8 12 16 20 `
  --onsite-only `
  --t 1 --alpha 0.5 --U -3 `
  --output-dir results\onsite_only
```

`--onsite-only` 强制 `t_prime=0,V=0`。脚本保存的是上、下自旋的一体跃迁矩阵和参数摘要，不会物化指数维度的完整多体哈密顿量。输出包括：

```text
hamiltonian_8x8.npz
hamiltonian_12x12.npz
...
hamiltonian_summary.json
```

不需要矩阵文件时使用 `--no-save-matrices`。

## 9. 单点 Pfaffian-Jastrow VMC

`run_vmc.py` 是最通用的单点入口。

### 9.1 非扩展吸引 Hubbard：s+pₓ+pᵧ

下面命令对应 10×10、掺杂 0.2、`U=-1.5`、`alpha=0.2`：

```powershell
python vmc_project\run_vmc.py `
  --lx 10 --ly 10 --bc-x APBC --bc-y PBC `
  --n-up 40 --n-down 40 `
  --t 1 --alpha 0.2 --t-prime 0 --U -1.5 --V 0 --mu 0 `
  --delta-s 0.30 --delta-d 0 `
  --delta-px-up 0.05 --delta-py-up-imag 0.02 `
  --delta-px-down 0.02 --delta-py-down-imag -0.05 `
  --bdg-mu -0.4 --jastrow-v-nn 0.04 --jastrow-v-nnn 0.02 `
  --active delta_s_real delta_px_up_real delta_py_up_imag `
           delta_px_down_real delta_py_down_imag bdg_mu `
           jastrow_v_nn jastrow_v_nnn `
  --iterations 6 --sr-samples 100 `
  --thermalization-sweeps 35 --sweeps-between-samples 2 `
  --final-samples 200 --final-thermalization-sweeps 80 `
  --seed 1520025 `
  --output results\u1p5_alpha02.json
```

非常重要：一旦显式提供 `--active`，它会替换默认活动参数列表。遗漏的参数即使初值非零也不会被 SR 更新。默认列表包含 d/p/Jastrow/BdG 参数，但不包含 `delta_s_real`；做 s 波优化时必须显式加入它。

### 9.2 纯 s 波基底

```powershell
python vmc_project\run_vmc.py `
  --lx 10 --ly 10 --n-up 40 --n-down 40 `
  --alpha 0.5 --t-prime 0 --U -1 --V 0 `
  --delta-s 0.25 --delta-d 0 `
  --delta-px-up 0 --delta-py-up-imag 0 `
  --delta-px-down 0 --delta-py-down-imag 0 `
  --active delta_s_real bdg_mu jastrow_v_nn jastrow_v_nnn `
  --iterations 8 --sr-samples 300 `
  --final-samples 1000 `
  --output results\s_only.json
```

### 9.3 d+p 排斥/扩展模型

```powershell
python vmc_project\run_vmc.py `
  --lx 10 --ly 10 --n-up 44 --n-down 44 `
  --t 1 --alpha 0.5 --t-prime 0 --U 3 --V 0.3 `
  --delta-s 0 --delta-d 0.30 `
  --delta-px-up 0.08 --delta-py-up-imag 0.05 `
  --delta-px-down 0.05 --delta-py-down-imag -0.08 `
  --iterations 8 --sr-samples 500 `
  --final-samples 2000 `
  --output results\dp_U3_V03.json
```

10×10 上 `N_up=N_down=44` 对应填充 0.88、空穴掺杂 0.12，并非精确 0.125。固定粒子数计算必须报告实际掺杂。

### 9.4 常用参数默认值

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `lx, ly` | 4, 4 | 晶格尺寸 |
| `bc_x, bc_y` | APBC, PBC | 边界条件 |
| `n_up, n_down` | 4, 4 | 固定粒子数 |
| `t, alpha, t_prime` | 1, 0.8, -0.2 | 动能参数 |
| `U, V, mu` | 4, 1, 0 | 相互作用和物理化学势 |
| `iterations` | 5 | SR 轮数 |
| `sr_samples` | 500 | 每轮 SR 样本数 |
| `thermalization_sweeps` | 100 | 每轮热化 sweeps |
| `sweeps_between_samples` | 2 | 样本间 sweeps |
| `learning_rate` | 0.03 | SR 步长 |
| `diagonal_shift` | 0.01 | SR 正则化 |
| `max_update_norm` | 0.1 | 单轮更新范数上限 |
| `final_samples` | 1000 | 最终测量样本数 |

一个 sweep 默认尝试 `N_up+N_down` 次全局单粒子移动。

### 9.5 继续精化一个点

`run_vmc.py` 没有自动 `--resume`。继续优化时，从旧 JSON 的 `optimized_parameters` 读取数值，作为新命令的初值，并使用新输出文件和新种子。PowerShell 查看结果：

```powershell
$r = Get-Content results\u1p5_alpha02.json -Raw | ConvertFrom-Json
$r.optimized_parameters | Format-List
$r.pairing_phase | Format-List
$r.final | Select-Object energy, energy_per_site, energy_standard_error, `
  acceptance_rate, mean_double_occupancy
```

判断收敛不能只看最后一轮能量最低。还应检查 `sr_history` 中：

- 参数是否趋于稳定；
- `update_norm` 是否变小；
- CG 是否收敛；
- 多轮能量差是否超过统计误差；
- 不同种子/初态是否到达相同能量盆地。

## 10. 强耦合 Gutzwiller VMC

`run_gutzwiller_vmc.py` 面向 d+p Pfaffian-Jastrow-Gutzwiller 波函数，默认 `gutzwiller_g=1.5`，并默认优化 `g`：

```powershell
python vmc_project\run_gutzwiller_vmc.py `
  --lx 6 --ly 6 --n-up 15 --n-down 15 `
  --t 1 --alpha 0.6 --t-prime -0.2 --U 8 --V 0.8 `
  --gutzwiller-g 1.2 `
  --iterations 10 --sr-samples 1000 `
  --final-samples 5000 `
  --output results\gutzwiller_U8_V08.json
```

该入口的命令行初态是 d+p，不提供 `--delta-s`。需要 onsite s 波时使用 `run_vmc.py`。对关键强耦合点应从 d-dominant、p-dominant 和混合初态分别运行，再用独立最终样本比较能量。

## 11. 优化 JSON 的结构与解读

`run_vmc.py` 输出 JSON 的主要对象：

| 字段 | 内容 |
| --- | --- |
| `lattice` | 尺寸和边界条件 |
| `particles` | `n_up,n_down` |
| `hamiltonian` | `t,alpha,t_prime,U,V,mu` |
| `active_parameters` | 实际参加 SR 的参数 |
| `initial_parameters` | 初始变分参数 |
| `optimized_parameters` | 最终变分参数 |
| `pairing_phase` | s/d/p 幅度、权重、chirality、标签 |
| `sr_history` | 每轮能量、误差、接受率、CG、更新后的参数 |
| `final` | 独立最终采样的能量分解和诊断 |
| `seed` | 随机种子 |

`energy_standard_error` 是总能量均值的误差近似；每格误差可除以 `Lx*Ly`。当前误差没有自动进行集成自相关时间或 blocking 修正，接受率低或链混合慢时应增大 `sweeps_between_samples` 并用不同种子复核。

`delta_s`、`delta_d` 和 `p_gap` 是试探波函数参数，不是严格多体激发谱隙。辅助 BdG 最小正能量同样只是生成 Pfaffian 核的辅助谱，不应直接当作实验单粒子谱隙。

## 12. s、pₓ、pᵧ 关联函数与长程序

推荐使用 `calculate_sp_pair_correlations.py`。它从优化 JSON 重建波函数并重新采样，同一批构型用于三个通道：

\[
C_{\mathrm{full}}^a(R)=\frac1N\sum_i
\langle\Delta_a^\dagger(i+R)\Delta_a(i)\rangle,
\]

\[
C_{\mathrm{eff}}^a(R)=C_{\mathrm{full}}^a(R)-C_{\mathrm{disc}}^a(R),
\]

其中 `disc` 是正常 Green 函数构成的 Wick 收缩背景。通道为：

- `s`：onsite `c_down*c_up`；
- `px`：上下自旋等自旋 x 键对的平均；
- `py`：上下自旋等自旋 y 键对的平均。

示例：

```powershell
python vmc_project\calculate_sp_pair_correlations.py `
  --input results\u1p5_alpha02.json `
  --samples 100 `
  --thermalization-sweeps 80 `
  --sweeps-between-samples 2 `
  --origins-per-sample 4 `
  --tail-min-distance 3.3333333333 `
  --seed 1520026 `
  --output-dir results\u1p5_alpha02_correlations `
  --plot
```

省略 `--tail-min-distance` 时使用 `min(Lx,Ly)/3`。`origins-per-sample` 控制每个位移随机抽取的平移原点数；提高它可降低原点抽样噪声，但成本近似线性增加。

输出：

```text
sp_pair_correlations_vs_distance.csv
sp_pair_correlations_details.json
sp_pair_correlations_vs_distance.png/.pdf  # Matplotlib 可用
sp_pair_correlations_vs_distance.svg       # Matplotlib 不可用时
```

径向误差和长距尾部误差使用保留共享 Monte Carlo 样本协方差的 leave-one-out jackknife。JSON 中的有限尺寸判据为：

1. 有效尾部平台为正；
2. 平台至少达到 3 个 jackknife 标准误；
3. 完整四点函数尾部也为正。

`finite_size_long_range_evidence=True` 只能说明该尺寸上存在统计显著的正平台。要判断热力学极限长程序，应对多个 L 比较 `C(r≈L/2)`，或外推 `S_pair(0)/N`。

### 12.1 旧版 p-only 关联

`calculate_p_wave_correlation.py` 计算完整的等时 p 波关联，不扣除 Wick 背景：

```powershell
python vmc_project\calculate_p_wave_correlation.py `
  --input results\optimized.json `
  --samples 500 --origins-per-sample 8 `
  --output-dir results\p_only
```

它适合与旧数据兼容；新的物理比较优先使用有效关联脚本。命令中的 `--U/--V/--alpha/...` 覆盖会用旧变分参数在新哈密顿量下重建波函数，但不会重新做 SR，不能替代真正的重新优化。

## 13. 有效配对动量分布

定义为

\[
N^{\mathrm{eff}}_{\zeta\text{-pair}}(k)=
\sum_R e^{+ik\cdot R}C^{\mathrm{eff}}_{\zeta\text{-pair}}(R).
\]

示例：

```powershell
python vmc_project\calculate_effective_pair_momentum.py `
  --input results\u1p5_alpha02.json `
  --channel s `
  --samples 300 `
  --thermalization-sweeps 100 `
  --sweeps-between-samples 2 `
  --origins-per-sample 8 `
  --seed 1520030 `
  --output-dir results\u1p5_alpha02_s_momentum
```

可选通道：

| 通道 | 含义 |
| --- | --- |
| `s`, `d` | onsite s、最近邻 d |
| `px_up`, `py_up` | 上自旋分辨 p 分量 |
| `px_down`, `py_down` | 下自旋分辨 p 分量 |
| `p_up`, `p_down` | 按优化复向量投影的自旋分辨 p 通道 |
| `p_average` | 上下自旋 p 通道平均 |
| `px_average`, `py_average` | 固定方向、上下自旋平均 |

输出：

```text
effective_pair_momentum_distribution.csv
effective_pair_correlation_real_space.csv
effective_pair_momentum_details.json
effective_pair_momentum_distribution.png
```

动量 CSV 给出 `(mode_x,mode_y,kx,ky)`、完整项、Wick 背景、有效项和误差。费米子可使用 APBC，但配对场是偶费米子对象，动量网格按周期配对动量 `2*pi*n/L` 输出。

同样，覆盖输入 JSON 中的哈密顿量参数不会重新优化波函数，应只用于控制测试；正式结果应先用目标参数重跑 `run_vmc.py`。

## 14. 多尺寸配对结构因子

先分别优化不同尺寸，并保持物理参数、掺杂定义、边界策略和变分基一致。然后：

```powershell
python vmc_project\measure_finite_size_pairing.py `
  --inputs results\L8.json results\L10.json results\L12.json `
  --samples 1000 `
  --thermalization-sweeps 150 `
  --sweeps-between-samples 3 `
  --pair-draws 64 `
  --seed 5000 `
  --output-dir results\finite_size_pairing
```

`--pair-draws` 是每个样本和通道块随机抽取的有效键对数。小晶格可使用 `--exact-bond-sum`，但成本随键对数量快速增长。

输出包括 `pair_structure_factors.csv/json` 和可选 PNG/PDF。有限尺寸序参量定义为

\[
m_{\mathrm{pair}}(L)=\sqrt{\max[S_{\mathrm{pair}}(L)/N,0]}.
\]

真正的长程序需研究 `S_pair/N` 或 `m_pair` 随 `1/L` 的外推，而不是只比较一个尺寸的绝对值。

## 15. U–V 相图

### 15.1 Jastrow d+p 扫描

```powershell
python vmc_project\scan_uv_phase_diagram.py `
  --lx 5 --ly 4 --doping 0.2 `
  --alpha 0.8 --t-prime -0.2 `
  --u-min 0 --u-max 4 --u-step 0.2 `
  --v-min 0 --v-max 1 --v-step 0.1 `
  --output-dir results\uv_jastrow
```

该入口不含 Gutzwiller 多初态边界解析，适合基线和快速扫描。

### 15.2 推荐的 Gutzwiller 多初态扫描

```powershell
python vmc_project\scan_uv_gutzwiller_multistart.py `
  --lx 5 --ly 4 --doping 0.2 `
  --alpha 0.8 --t-prime -0.2 `
  --u-min 0 --u-max 4 --u-step 0.2 `
  --v-min 0 --v-max 1 --v-step 0.1 `
  --output-dir results\uv_gutzwiller
```

默认网格是 21×11=231 点。默认 5×4、16 个电子可精确实现 0.2 掺杂。对 `V=0`，该脚本强制 p 波参数和活动坐标为零；对 `V>0` 使用 d+p+Jastrow+Gutzwiller。粗扫后，相边界候选点从混合、纯 d、纯 p 三种初态分别优化，以独立最终采样的最低能量选择结果。

断点恢复：

```powershell
python vmc_project\scan_uv_gutzwiller_multistart.py `
  --output-dir results\uv_gutzwiller --resume
```

只重绘：

```powershell
python vmc_project\scan_uv_gutzwiller_multistart.py `
  --output-dir results\uv_gutzwiller --plot-only
```

不要让不同晶格、掺杂或网格共用同一 `--resume` 目录。

主要输出：

```text
uv_preliminary.csv
uv_boundary_candidates.csv
uv_scan.csv
uv_phase_diagram.png
uv_phase_diagram.pdf
uv_scan_config.json
```

若 `selection_ambiguous=True`，最低和次低候选态的能量差没有超过联合误差，不能把相标签视为已经解析。应增加边界样本、换种子并扩展初态集合。

## 16. 相标签和能隙定义

代码定义

\[
\Delta_{p,\sigma}=\sqrt{(|\Delta_{px,\sigma}|^2+|\Delta_{py,\sigma}|^2)/2},
\]

\[
\Delta_p=\sqrt{(\Delta_{p,\uparrow}^2+\Delta_{p,\downarrow}^2)/2}.
\]

s、d、p 权重由三个幅度平方归一化。默认较小通道达到主通道 5% 时，变分参数分类可标记为 coexistence。p chirality 为

\[
\chi_\sigma=\frac{2\operatorname{Im}(\Delta^*_{px,\sigma}\Delta_{py,\sigma})}
{|\Delta_{px,\sigma}|^2+|\Delta_{py,\sigma}|^2}.
\]

这些标签只描述优化参数。若 p_gap 非零但 p 关联尾部不显著，应报告“变分参数中含 p 分量，但未确认 p 波长程序”，不能仅按 `dominant_phase` 宣布真实共存相。

## 17. 采样与 SR 参数调整

### 17.1 接受率

经验性诊断：

- 接受率约 0.2–0.6 通常较易使用；
- 低于约 0.15 时应增加热化和样本间 sweeps，并检查 Jastrow/Gutzwiller 是否过强；
- 很高的接受率不自动表示独立性好，仍需检查构型和能量自相关。

该范围不是严格最优标准。强各向异性、接近节点或强投影状态可能自然具有较低接受率。

### 17.2 SR 不稳定

如果参数剧烈震荡、CG 残差大或能量频繁跳变：

1. 增加 `--sr-samples`；
2. 将 `--diagonal-shift` 从 `0.01` 增到 `0.03` 或 `0.1`；
3. 降低 `--learning-rate`；
4. 降低 `--max-update-norm`；
5. 增加 `--thermalization-sweeps` 和 `--sweeps-between-samples`；
6. 检查初态是否接近 Pfaffian 节点。

### 17.3 全局最优与多种子

可以并且应该用不同种子和不同初态搜索全局较优解。推荐至少比较：

- s-dominant、d-dominant、p-dominant 和混合初态中与物理问题相关的子集；
- 不同 p chirality 初态；
- 多个 `bdg_mu` 和 Jastrow 初值；
- 至少 3 个独立随机种子。

选择标准是独立最终采样的能量及联合误差，而不是 SR 训练轨迹中偶然最低的一轮。若候选能量差小于联合标准误，应报告简并/未解析，而不是强行选相。

## 18. 性能建议

- 先在 4×4 或小样本下用 `--quick` 验证命令。
- 10×10 正式关联计算先用 40–100 样本估计耗时，再提高统计量。
- `origins-per-sample`、`pair-draws` 和关联样本数近似线性增加测量成本。
- 20×20 的优化和四点函数非常昂贵；构建一体矩阵很快不代表 VMC 采样也快。
- 长任务为每个参数点使用独立输出路径，避免覆盖。
- 接受率低时，优先增大样本间 sweeps；单纯增加高度相关的样本数可能低估误差。

## 19. 常见问题

### 19.1 输入命令后没有启动

依次检查：

```powershell
Get-Location
Test-Path .\vmc_project\run_vmc.py
python --version
python .\vmc_project\run_vmc.py --help
```

如果使用多行 PowerShell 命令，反引号必须在每行末尾且后面没有空格。路径含空格时使用引号。

### 19.2 `python` 不是可识别命令

使用 `py -3`，激活 `.venv`，或填写 `python.exe` 的完整路径。不要只双击 Python 脚本，因为长任务需要终端日志和参数。

### 19.3 `--mu` 为什么不改变填充

因为主流程固定 `N_up,N_down`。改变粒子数或相图脚本的 `--doping`。`GrandCanonicalMetropolisSampler` 存在于底层模块，但不是当前 Pfaffian 主入口的默认工作流。

### 19.4 Matplotlib 不可用

安装：

```powershell
python -m pip install matplotlib
```

s/p 关联脚本会自动生成 SVG。有效动量分布的后备图需要 Pillow。有限尺寸结构因子脚本在没有 Matplotlib 时保留 CSV/JSON 并跳过图。

### 19.5 p 波序参量明显偏大

检查是否：

- 初始 p 太大而 SR 轮数不足；
- `--active` 漏掉 s/d 或 Jastrow，导致 p 吸收其他通道的变分自由度；
- 只根据 `p_gap` 而没有计算 vertex-subtracted p 关联；
- 采样数过少或接受率过低；
- 没有比较 p-only、d-only/s-only 与混合态的最终能量；
- 边界条件或有限尺寸抬高了某个 p 分量。

### 19.6 关联或动量分布偏小

可能原因包括 Wick 背景被扣除、有限粒子数投影、通道归一化、随机原点数太少、变分态未收敛、真实弱耦合能隙很小，或峰分散到多个动量点。应同时查看 `full`、`disconnected`、`effective`，不要只看一个数。

### 19.7 能量出现虚部

Hermitian 哈密顿量的精确能量应为实数。有限采样和复 Pfaffian 可留下与统计噪声相当的小虚部。若虚部超过误差尺度或长期不随样本增加而下降，应检查配对矩阵反对称性、APBC 相位、节点和 local-energy 比值。

### 19.8 运行很久没有新日志

某些环境会缓冲标准输出。确认进程仍在运行，并检查输出文件是否在结束后一次写入。不要因为暂时无日志就重复启动同一输出路径的任务。

## 20. 可复现性清单

正式结果至少保存：

1. 完整命令；
2. Python、NumPy、Matplotlib 版本；
3. 晶格、边界、实际 `N_up,N_down` 和实际掺杂；
4. `t,alpha,t_prime,U,V,mu`；
5. 活动参数列表和初始参数；
6. SR/最终采样设置与随机种子；
7. 优化 JSON、关联 CSV/JSON，而不只是图片；
8. 接受率、能量虚部和误差；
9. 多种子/多初态候选的能量与联合误差；
10. 至少两个以上尺寸的有限尺寸比较。

## 21. 权威参数与代码验证

脚本更新后，参数默认值可能变化。始终以本机 `--help` 为最终权威：

```powershell
python vmc_project\run_vmc.py --help
python vmc_project\run_gutzwiller_vmc.py --help
python vmc_project\build_finite_size_hamiltonians.py --help
python vmc_project\calculate_sp_pair_correlations.py --help
python vmc_project\calculate_effective_pair_momentum.py --help
python vmc_project\measure_finite_size_pairing.py --help
python vmc_project\scan_uv_gutzwiller_multistart.py --help
```

更改核心代码后重新运行测试。`tests/manual_hubbard_small.py` 是计算较重的手工验证脚本，不在自动发现流程中。
