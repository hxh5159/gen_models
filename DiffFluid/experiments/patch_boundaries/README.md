# Darcy 压力场的 patch 接缝实验

用 OneScience DiffFluid-DDM 的 Darcy 配置比较两个改动，训练和推理继续使用原项目的流程。两个实验的入口和结果位于本目录。

| 实验 | 输入 patch | token 网格 | 输出头 |
| --- | --- | --- | --- |
| 原版 | 5 × 5 | 17 × 17 | 5 × 5 硬拼接 |
| 小 patch | 3 × 3 | 29 × 29 | 3 × 3 硬拼接 |
| 重叠输出 | 5 × 5 | 17 × 17 | 7 × 7 输出，按步长 5 做加权融合 |

小 patch 复用原训练和推理脚本，由 [独立配置](patch3_darcy.yaml) 设置 patch 大小。85 × 85 被补齐为 87 × 87，输出再裁回原尺寸。重叠输出通过 [实验入口](run_overlap.py) 替换最后的投影和拼接层。相邻的输出块重叠 2 个格点，`Fold` 分别累加带权输出和权重，再逐点相除。重叠实验的检查点使用实验入口推理。

## 测试结果

原版参考提交为 `4742a7d`，复用了它在相同测试集上的预测。本次使用同一块 RTX 5090 Laptop GPU。每组进行了 50 轮训练、550 次优化器更新，均使用第 31 轮的最佳验证检查点。误差越小越好。一阶差分误差以反归一化压力的相邻格点差计算。

| 实验 | 相对 L2 | 接缝差分 MAE | 块内差分 MAE | 全部内部边差分 MAE | 接缝 / 块内 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 5 × 5 | 0.44960 | 8.4243e−4 | 2.5539e−4 | 3.6645e−4 | 3.30 |
| 小 patch 3 × 3 | 0.69645 | 8.9919e−4 | 1.9566e−4 | 4.3334e−4 | 4.60 |
| 5 × 5 输入、7 × 7 重叠输出 | 0.55546 | 6.2427e−4 | 3.0158e−4 | 3.6263e−4 | 2.07 |

重叠输出把 5 格点接缝处的绝对差分误差降低了 **25.9%**，相对 L2 升高了 **23.5%**。因此它缓解了接缝，但这次训练的整体压力误差仍高于原版。小 patch 在旧的 5 格点网格上接缝比接近 1，在自己的 3 格点网格上接缝比升到 4.60，表明接缝随网格变细。小 patch 平均每轮训练加验证约 2.16 秒，原版和重叠输出分别约 0.57、0.59 秒。计时来自单次运行，训练结果使用同一随机种子。

![同一个 Darcy 测试样本的真值、三组预测和绝对误差](results/patch_boundary_fields.png)

[完整接缝指标](results/patch_boundary_metrics.json) · [小 patch 评估](results/patch3_evaluation.json) · [重叠输出评估](results/overlap_evaluation.json) · [小 patch 训练历史](results/patch3_train_history.json) · [重叠输出训练历史](results/overlap_train_history.json)

## 复现命令

从 `DiffFluid/` 执行。根据 [项目说明](../../README.md) 准备真实 Darcy 数据。三组均使用 180 条训练、20 条验证和 50 条测试数据，训练 50 轮，种子为 0，使用 FP32 和 100 步 legacy 采样。

```bash
DATA=data/piececonst_r421_N1024_smooth2.mat
RUNS=runs/patch_boundaries
BASE=conf/diff_fluid_darcy.yaml
PATCH3=experiments/patch_boundaries/patch3_darcy.yaml
OVERLAP=experiments/patch_boundaries/run_overlap.py

python scripts/train.py --config "$BASE" --data-path "$DATA" --device cuda --precision fp32 --run-dir "$RUNS/baseline"
python scripts/infer.py --config "$BASE" --data-path "$DATA" --device cuda --checkpoint "$RUNS/baseline/checkpoints/best.pt" --num-steps 100 --sampler legacy --out-dir "$RUNS/baseline/legacy"

python scripts/train.py --config "$PATCH3" --data-path "$DATA" --device cuda --precision fp32 --run-dir "$RUNS/patch3"
python scripts/infer.py --config "$PATCH3" --data-path "$DATA" --device cuda --checkpoint "$RUNS/patch3/checkpoints/best.pt" --num-steps 100 --sampler legacy --out-dir "$RUNS/patch3/legacy"

python "$OVERLAP" train --config "$BASE" --data-path "$DATA" --device cuda --precision fp32 --run-dir "$RUNS/overlap"
python "$OVERLAP" infer --config "$BASE" --data-path "$DATA" --device cuda --checkpoint "$RUNS/overlap/checkpoints/best.pt" --num-steps 100 --sampler legacy --out-dir "$RUNS/overlap/legacy"

python experiments/patch_boundaries/compare.py --baseline "$RUNS/baseline/legacy" --patch3 "$RUNS/patch3/legacy" --overlap "$RUNS/overlap/legacy" --output-dir "$RUNS/comparison"
```

训练、检查点和预测数组使用各自的运行目录。对比脚本核验三组真值完全一致，在保留的内部区域上，分别计算跨 patch 接缝和块内边的预测一阶差分误差。剔除外侧各 5 个格点可减少物理边界对指标的影响。机器可读指标还包含沿相同 5 格点网格的对照。
