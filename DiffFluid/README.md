# DiffFluid-DDM 二维流场预测

这里复现 OneScience 发布的 DiffFluid-DDM。项目来源、版本、许可证和预训练权重校验值见 [UPSTREAM.md](UPSTREAM.md)。模型方法见 [DiffFluid 论文](https://arxiv.org/html/2409.13665v1)。训练日志、测试指标和预测图见 [复现结果](results/README.md)。

| 任务 | 条件输入 | 预测目标 | 网格 | 模型参数量 |
| --- | --- | --- | --- | ---: |
| Navier–Stokes | 前 10 帧涡量 | 后 10 帧涡量 | 64 × 64 | 33,346,816 |
| Darcy flow | 渗透系数场 | 稳态压力场 | 85 × 85 | 32,637,721 |

默认实验从连续的 200 条开发样本中划出 180 条训练和 20 条验证，随后取 50 条独立测试。归一化统计量只从训练数据估计。每轮保留 11 个完整的 16 样本训练批次，两项任务分别训练 50 轮。论文还研究了翼型 Euler 方程，OneScience 发布包提供上表两项任务的训练和评估代码。

## 环境与数据

先安装支持所用显卡的 [PyTorch](https://pytorch.org/get-started/locally/)，再执行：

```bash
python -m pip install -r requirements.txt
```

本次使用 Python 3.13.5、PyTorch 2.8.0+cu128 和 NVIDIA RTX 5090 Laptop GPU。CLI 支持 `--device cpu`，适用于小规模诊断。

从 [FNO 数据发布目录](https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-?usp=sharing) 获取下列数据，将文件放入本目录下的 `data/`，也可在每条命令中传入 `--data-path`。Darcy 原始 MAT 也可从 [OneScience HNO-Darcy](https://www.modelscope.cn/models/OneScience/HNO-Darcy) 的文件列表获取。MAT 和含有准确文件名的 ZIP 都可以直接读取。

| 文件 | 本次用到的数据及校验 |
| --- | --- |
| `NavierStokes_V1e-5_N1200_T20.zip` | `u` 为 `1200×64×64×20`。ZIP SHA-256 为 `dcd934da75163064d5c2f0c3d1ff66fb9ea53301e7396c767ac2829fe2e2867d`。内部 MAT SHA-256 为 `b4995d0180ec15f06878e17527fd3e08a8f504bbc059ee025caffad11a9a82c0`。 |
| `piececonst_r421_N1024_smooth2.mat` | `coeff` 和 `sol` 均为 `1024×421×421`，读取后双线性缩放至 85×85。MAT SHA-256 为 `c6522cf6cb3a8c4818268b2b07464a85e55ecd7206a23b4b1ac435bfae2e3eb5`。 |

## 训练、推理与评估

以下为 Navier–Stokes 命令。在 Darcy 实验中，把配置换成 `conf/diff_fluid_darcy.yaml`，运行目录换成 `runs/darcy`，绘图任务换成 `darcy`。

```bash
python scripts/smoke_test.py --device cuda
python scripts/train.py --config conf/diff_fluid.yaml --device cuda --run-dir runs/ns
python scripts/infer.py --config conf/diff_fluid.yaml --checkpoint runs/ns/checkpoints/best.pt --num-steps 100 --sampler legacy --device cuda --out-dir runs/ns/legacy
python scripts/evaluate.py --predictions-dir runs/ns/legacy --metrics-out runs/ns/legacy/evaluation.json
python scripts/plot_results.py --task ns --results-dir runs/ns/legacy --history runs/ns/logs/train_history.json --output runs/ns/legacy/fields.png
```

Darcy 的独立诊断入口为 `python scripts/smoke_test_darcy.py --device cuda`。也可以给 `train.py` 增加 `--smoke`，在真实数据子集上训练小模型两轮并生成可用于推理的检查点。训练脚本保存验证损失最低的 `best.pt`、最后一轮的 `last.pt` 和逐轮训练记录。推理脚本保存原物理量与归一化空间的预测、真值和指标。评估脚本支持直接加载检查点和复用已保存预测两种方式。

两份上游权重的元数据均为 Darcy，`best.pt` 来自第 31 轮，`last.pt` 来自第 50 轮。下载方式与 SHA-256 见 [UPSTREAM.md](UPSTREAM.md)。使用它们时请指定 Darcy 配置和对应的 `--checkpoint`。发布的代码目录保留权重下载来源，数据和检查点由本地实验目录管理。

默认的 `--sampler legacy` 执行上游的逆向更新，用于对照 OneScience 的公开结果。`--sampler ddim` 使用实际选取的下一个噪声步，保留 DDIM 更新的噪声方向项。默认训练配置保留上游的加噪行为与实际生效的无 warmup 余弦学习率。Gaussian 消融需要在配置里将 `diffusion.multi_res.enabled` 改为 `false`，再从头训练。

## 文件与模型

| 文件 | 作用 |
| --- | --- |
| `model/dit.py` | 拼接加噪目标和条件场，用卷积切块，加入位置与扩散步编码，经 12 个带 adaLN-Zero 的 DiT 块后投影回原网格。配置使用宽度 384、6 个注意力头，NS 和 Darcy 的 patch 分别为 8 和 5。 |
| `model/diffusion.py` | 建立 1,000 步线性 beta 调度，负责前向加噪和两种逆向更新。 |
| `model/multi_res_noise.py` | 上游同分辨率噪声叠加与退火、可选真正的多网格插值噪声以及高斯消融。 |
| `model/losses.py` · `model/metrics.py` | 训练最小化噪声预测的 MSE + 0.5 L1。评估在反归一化的物理场上计算每个样本的相对 L2，再对样本取平均。 |
| `model/fno_datasets.py` · `model/dataloaders.py` | 精确读取 MAT 或 ZIP 成员，划分样本，执行 Darcy 缩放与训练集归一化。 |
| `model/config.py` · `model/runtime.py` | YAML 配置、模型装配、设备和精度设置，以及兼容上游 NumPy 统计量的受限检查点加载。 |
| `conf/diff_fluid*.yaml` | 两个数据集的输入、网络、扩散和训练参数。 |
| `conf/metrics.json` · `conf/train_history.json` | 上游发布的 Darcy 测试记录和训练历史。 |
| `scripts/train.py` · `scripts/infer.py` · `scripts/evaluate.py` · `scripts/plot_results.py` | 从训练到预测、评估与可视化的入口。 |
| `scripts/smoke_test*.py` | 使用小模型验证读数、前向和反向传播、验证损失和采样。 |
| `scripts/*job*.sh` | 对应 Python 入口的 Bash/Slurm 包装。使用 Slurm 时从项目根目录提交，并在提交参数中指定集群分区和 GPU 资源。 |
| `configurations.json` | OneScience 模型发布平台的包元数据。 |

