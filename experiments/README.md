# experiments/ — 复现工具与结果

本目录包含 AME_Locomotion 复现过程中新增的工具脚本、实验产物与报告图表。原有训练/评估入口
（`run_train.sh`、`run_play.sh`、`scripts/rsl_rl/*.py`）保持不动，仅对 `scripts/rsl_rl/play.py`
做了一处向后兼容的导入补丁（见 `setup_env.sh` 注释与报告 2.3 节问题 ④）。

## 脚本

| 脚本 | 作用 |
| --- | --- |
| `setup_env.sh` | 从零创建 conda 环境并安装 Isaac Sim 5.1.0 / Isaac Lab 2.3.2 / RSL-RL 3.0.1 |
| `check_checkpoints.py` | 纯 PyTorch 校验两个预训练检查点的结构、参数量与注意力形状（无需启动仿真） |
| `validate_env.py` | 在 Isaac Sim 中创建任务、检查观测/动作/射线维度并执行零动作步进 |
| `eval_policy.py` | 统一评估：速度跟踪指标、摔倒统计、视频录制、注意力导出、地形盲消融（`--blind`） |
| `plot_results.py` | 由 `results/` 与 tensorboard 日志生成报告图表 |

## 常用命令

```bash
bash experiments/setup_env.sh          # 环境
conda activate ame_locomotion
export OMNI_KIT_ACCEPT_EULA=YES

python experiments/check_checkpoints.py
python experiments/validate_env.py --task AME-G1-29DOF-v0 --num_envs 16 --steps 30 --headless

# 预训练策略：粗糙地形
python experiments/eval_policy.py --checkpoint pretrained/ame1.pt \
    --task AME-G1-29DOF-v0 --num_envs 64 --steps 1500 --seed 42 \
    --out experiments/results/eval_ame1_rough --label ame1_rough

# 预训练策略：梅花桩 + 视频
python experiments/eval_policy.py --checkpoint pretrained/ame1.pt \
    --task AME-G1-29DOF-Play-v0 --num_envs 1 --steps 1000 --video --video_length 300 \
    --out experiments/results/eval_ame1_stakes --label ame1_stakes

# 地形盲消融
python experiments/eval_policy.py --checkpoint pretrained/ame1.pt --blind \
    --task AME-G1-29DOF-v0 --num_envs 64 --steps 1500 --seed 42 \
    --out experiments/results/eval_ame1_blind --label ame1_blind

# 缩比训练
python scripts/rsl_rl/train.py --task AME-G1-29DOF-v0 --headless \
    --num_envs 1024 --max_iterations 1500 --run_name ame_scaled_1024x1500 --logger tensorboard

# 图表
python experiments/plot_results.py \
    --eval-dir experiments/results/eval_ame1_rough \
    --eval-dir experiments/results/eval_ame2_rough \
    --eval-dir experiments/results/eval_ame1_stakes \
    --eval-dir experiments/results/eval_ame2_stakes \
    --eval-dir experiments/results/eval_ame1_blind \
    --train-log logs/rsl_rl/g1_ame/<run> --out experiments/results/figures
```

## 产物

```
experiments/results/
├── eval_ame1_rough/    metrics.json, timeseries.npz, attention.npz
├── eval_ame2_rough/
├── eval_ame1_stakes/   + videos/*.mp4
├── eval_ame2_stakes/   + videos/*.mp4
├── eval_ame1_blind/
└── figures/            metrics_compare.png, attention_*.png, timeseries_*.png,
                        stakes_montage_*.png, training_curve.png
```

`eval_policy.py` 约定的评估口径（详见报告 3.1 节）：

- **粗糙地形**：`AME-G1-29DOF-v0`，64 环境 × 1500 步（30 s），随机速度指令，seed 42；
- **梅花桩**：`AME-G1-29DOF-Play-v0`，1 环境 × 1000 步（20 s），固定 1.0 m/s，seed 7；
- **地形盲**：与粗糙地形相同，但把观测末尾的高程图（33×21×3）置零；
- 摔倒 = `base_contact` 终止；超时（20 s）不计入摔倒。
