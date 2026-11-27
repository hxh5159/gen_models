# DiffFluid-DDM 复现结果

两项任务均通过真实 FNO 数据诊断，并从随机初始化完成 50 轮训练。每项使用 180 条训练、20 条验证和 50 条独立测试样本。训练保留每轮 11 个全批次，选择验证噪声损失最低的检查点做测试。运行使用单卡 RTX 5090 Laptop、FP32 和 PyTorch 的 `high` 矩阵乘法精度。训练与采样随机种子均为 0。推理为 100 步，`eta=0`。相对 L2 在反归一化后的物理场上逐样本计算，再取均值。

| 任务 | 检查点来源 | 采样 | 最佳或保存轮次 | 测试相对 L2 | 完整指标 |
| --- | --- | --- | ---: | ---: | --- |
| Navier–Stokes | 本次从头训练 | OneScience legacy | 46 | 4.619143 | [JSON](navier_stokes_legacy.json) |
| Navier–Stokes | 同一本次检查点 | DDIM | 46 | 137.217919 | [JSON](navier_stokes_ddim.json) |
| Navier–Stokes | Gaussian 消融，从头训练 | DDIM | 43 | 123.618359 | [JSON](navier_stokes_gaussian_ddim.json) |
| Darcy | 本次从头训练 | OneScience legacy | 31 | 0.449603 | [JSON](darcy_legacy.json) |
| Darcy | 同一本次检查点 | DDIM | 31 | 40.732614 | [JSON](darcy_ddim.json) |
| Darcy | 上游 `best.pt` | OneScience legacy | 31 | 0.454240 | [JSON](darcy_upstream_best.json) |
| Darcy | 上游 `last.pt` | OneScience legacy | 50 | 0.443205 | [JSON](darcy_upstream_last.json) |

- 发布包记录的 [Darcy 相对 L2](../conf/metrics.json) 为 **0.454221**。本地复测其 `best.pt` 相差约 **0.000019**。上游提供的两份权重都是 Darcy。Navier–Stokes 的结果来自从头训练。
- 同一测试集上，Navier–Stokes 将最后一帧观测复制到全部预测帧时，相对 L2 为 **0.729717**。Darcy 用 180 条训练样本的空间平均压力场预测全部测试样本时，相对 L2 为 **0.250065**。两项复现的误差都高于各自的简单基线。
- 上游训练把同分辨率的噪声相加，并对叠加后的噪声施加整体退火。在最高扩散步，训练噪声的理论标准差约为 0.00158，推理的初始噪声标准差为 1。这个差异可能影响采样。当前权重换成正确的跳步 DDIM 后，误差反而增大。50 轮 Gaussian 消融也未恢复准确的 Navier–Stokes 预测。

## Navier–Stokes 涡量

图中给出相对 L2 最接近测试集误差中位数的样本，展示预测窗口的第 1、5、10 帧。预测与真值使用相同的色标，可见涡量幅值和小尺度噪声偏差。

![Navier–Stokes 涡量真值、预测、误差和训练历史](navier_stokes.png)

[训练历史](navier_stokes_history.json) · [Gaussian 消融训练历史](navier_stokes_gaussian_history.json)

## Darcy 压力

图中给出相对 L2 最接近测试集误差中位数的样本。压力预测呈现块状纹理，峰值和边界压力偏差可在绝对误差图中看到。

![Darcy 压力真值、预测、误差和训练历史](darcy.png)

[训练历史](darcy_history.json)
