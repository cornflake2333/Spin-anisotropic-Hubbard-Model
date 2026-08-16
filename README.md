# 自旋各向异性 Hubbard 模型变分蒙特卡洛项目

本目录实现二维正方晶格自旋各向异性 Hubbard/扩展 Hubbard 模型的有限尺寸变分蒙特卡洛（VMC）计算。核心流程使用固定粒子数的 Pfaffian 配对波函数、密度 Jastrow 因子、可选软 Gutzwiller 因子、Metropolis 采样，以及由共轭梯度法求解的随机重构（SR）优化。

当前支持：

- PBC/APBC 正方晶格和 4×4、8×8、10×10、12×12、16×16、20×20 等尺寸；
- 交叉型自旋各向异性跃迁；
- onsite s 波、最近邻 d 波和等自旋三重态 pₓ/pᵧ Pfaffian 配对；
- onsite Hubbard `U`、同自旋最近邻吸引 `V`、次近邻跃迁 `t_prime`；
- Pfaffian-Jastrow 与 Pfaffian-Jastrow-Gutzwiller 两类变分态；
- local energy、SR-CG 优化、U–V 扫描、多初态比较；
- s/p 实空间关联、有效（Wick 背景扣除）配对动量分布和有限尺寸配对结构因子。

## 最快开始

以下命令假设当前目录为工作区根目录 `C:\Users\Lenovo\workspace`。

```powershell
python -m pip install -r vmc_project\requirements-vmc.txt
python vmc_project\run_vmc.py --quick --output results\smoke_vmc.json
```

运行自动测试：

```powershell
Push-Location vmc_project
python -m unittest discover -s ..\tests -p "test_*.py" -v
Pop-Location
```

## 常用入口

| 任务 | 入口脚本 |
| --- | --- |
| 单点 Pfaffian-Jastrow VMC | `run_vmc.py` |
| 强耦合 d+p Gutzwiller VMC | `run_gutzwiller_vmc.py` |
| 构建多尺寸哈密顿量 | `build_finite_size_hamiltonians.py` |
| s、pₓ、pᵧ 有效关联随距离 | `calculate_sp_pair_correlations.py` |
| 有效配对动量分布 | `calculate_effective_pair_momentum.py` |
| d/p 有限尺寸结构因子 | `measure_finite_size_pairing.py` |
| Jastrow U–V 扫描 | `scan_uv_phase_diagram.py` |
| Gutzwiller 多初态 U–V 扫描 | `scan_uv_gutzwiller_multistart.py` |

查看任意入口的权威参数列表：

```powershell
python vmc_project\run_vmc.py --help
python vmc_project\calculate_sp_pair_correlations.py --help
python vmc_project\calculate_effective_pair_momentum.py --help
```

## 符号约定

- `U > 0`：onsite 排斥；`U < 0`：onsite 吸引。例如吸引势大小 1.5 必须写成 `--U -1.5`。
- 哈密顿量含 `-V Σ<n_iσ n_jσ>`，因此 `V > 0` 表示同自旋最近邻吸引。
- 非扩展 Hubbard 模型使用 `--t-prime 0 --V 0`。
- 自旋各向异性为 `t_up,x=t`、`t_up,y=alpha*t`、`t_down,x=alpha*t`、`t_down,y=t`。
- 固定粒子数运行中的填充由 `--n-up`、`--n-down` 决定；物理 `--mu` 只给出常数能量位移。
- `--bdg-mu` 是改变试探波函数的变分参数，不等同于物理 `--mu`。

## 重要限制

本项目是研究型参考实现，不是热力学极限求解器。输出的 `delta_s`、`delta_d`、`p_gap` 是变分参数，不自动等于实验谱隙；单一尺寸上的非零长距平台只能称为有限尺寸证据。可靠相判定应结合多个随机种子、多初态能量比较，以及多个晶格尺寸的外推。

完整安装、模型定义、复制即用命令、输出字段、相图流程和故障排查见 [USAGE.md](USAGE.md)。
