# 轻量级单图超分辨率实验

六组核心实验共用数据、模型构造器、训练器和评价程序。按编号切换配置，各自从头训练 ×4，种子 3407、有效 batch 64、250,000 次成功更新。低分辨率训练裁剪为 64×64，对应高分辨率目标为 256×256。可单独复制整个 `sr_experiments/` 目录或解压同名 ZIP 到服务器。

| 项目目录 | 内容 |
| --- | --- |
| `configs/` | 六份核心实验 JSON，以及 `pilot/` 和 `formal/` 中的历史配方 |
| `implementation/` | R1、R2 和对照模型的算子、CPU 参考检查与调试配置 |
| `training/` | 模型工厂、数据读取、训练恢复、质量评测和测速；测试位于 `training/tests/` |
| `tools/` | 数据准备、统一启动器生成、跨进程恢复检查 |
| `results/` | 核心结果 CSV 模板。启动器将每组实测日志与权重写入 `runs/` |

| 编号 | 模型配置 | 该组考察的因素 |
| --- | --- | --- |
| [TR01](configs/TR01.json) | R0 | 每层刷新候选，基线 |
| [TR02](configs/TR02.json) | R1-A | 3 个 4 层阶段，阶段内复用候选 |
| [TR03](configs/TR03.json) | R1-B | 在 R1-A 上按 ρ=0.75 渐进收缩；亦用作后续对照 |
| [TR05](configs/TR05.json) | R2 | 在 R1-B 结构上引入粗上下文关系引导 |
| [TR06](configs/TR06.json) | FFN | 在 R1-B 结构上将 FFN 宽度从 96 增至 103 |
| [TR07](configs/TR07.json) | Fuse | 在 R1-B 的每个阶段末融合粗特征 |

六组都调用 [training/model.py](training/model.py) 中的 `build_model`，阶段路由和筛选在 [device_ops.py](implementation/device_ops.py)，R1、R2 和两种对照的结构分别见 [R1](implementation/r1_progressive.py)、[R2](implementation/r2_reference.py)、[FFN/Fuse](implementation/control_references.py)。[训练与恢复](training/engine.py)、[评测与测速](training/evaluation.py)按同一口径运行。TR05–TR07 复用 TR03 的基线成绩，各自初始化权重。五库指标和 3090 成本填入[同一张结果表](results/01_核心实验结果.csv)的对应行。

## 安装和检查

在包含本 README 的目录下执行。先按目标机驱动安装支持 CUDA 的 PyTorch 2.8，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

在 CPU 机器上可先运行小图、合成数据和恢复测试；有 CUDA 的机器会额外运行 GPU 用例。

```bash
python -m unittest discover -s training/tests -q
```

## 在 RTX 3090 上准备 ×4 数据

在项目根目录执行一次。准备程序生成六份正式配置和试跑配置，检查各模型与对应 CPU 参照的路由、候选、输出和梯度，再生成共用的正式数据清单 `pairs.csv` 与测速面板 `timing_panel.csv`。

```bash
python -m tools.prepare_core --data-root /实际数据根目录 --device cuda:0 --output runs/core
```

| 用途 | 相对数据根目录的典型位置 | 图对 |
| --- | --- | ---: |
| DIV2K 训练 | `DIV2K_train_HR/`、`DIV2K_train_LR_bicubic/X4/` | 800 |
| DIV2K 验证 | `DIV2K_valid_HR/`、`DIV2K_valid_LR_bicubic/X4/` | 100 |
| 五个测试集 | `TestDataSR/HR/<库>/x4/`、`TestDataSR/LR/LRBI/<库>/x4/` | Set5 5、Set14 14、BSD100 100、Urban100 100、Manga109 109 |

DIV2K 的典型配对为 `0001.png` 和 `0001x4.png`。也支持 `benchmark/<库>/HR/` 和 `benchmark/<库>/LR_bicubic/X4/`。其他布局可传 `--manifest 现有清单.csv`，清单字段为 `image_id,dataset_id,split,scale,lr_path,hr_path`。只有 DIV2K 时可先加 `--train-only`，最终测试再提供单独的五库清单。

## 按实验编号训练与评测

首次上机先在真实数据上做恢复检查和短训。将 `id` 改为对应编号即可运行同一组命令。准备目录中的 `preparation.json` 记录每个模型的检查结果和共用面板身份。

```bash
id=TR01
bash runs/core/run.sh "$id" resume-check
bash runs/core/run.sh "$id" pilot
bash runs/core/run.sh "$id" train
bash runs/core/run.sh "$id" test
bash runs/core/run.sh "$id" benchmark
```

每组独立写入 `runs/core/runs/<编号>/attempt01/`。每 2,500 步验证，每 25,000 步保留长期检查点；正式结果取 `checkpoints/step_00250000.pt`。需要恢复时，从 `latest_checkpoint.json` 取路径后运行 `bash runs/core/run.sh "$id" resume /实际路径/step_XXXXXXXX.pt`。旧日志超前或已有失败记录时，指定 `RUN_DIR` 为该编号的新 attempt 目录，恢复和后续评测沿用同一路径。

若准备时启用 `--train-only`，测试命令为 `bash runs/core/run.sh "$id" test /实际路径/五库清单.csv`。将 `five_sets/quality_summary.csv` 中五个完整数据集的 `mean_psnr_db`、`mean_ssim` 填入对应行；参数个数来自 `timing_128/complexity.json`，延迟和显存取 `timing_128/timing_summary.csv` 中 `synchronized_model_wall` 行的 `mean_ms` 和 `peak_allocated_bytes / 1048576`。

## 原扩展协议

逐批命令、选型及成本校准示例见[扩展实验协议](docs/EXPERIMENTS.md)。数据清单、恢复和结果汇总命令见[CLI 参考](docs/CLI.md)。

原 26 项候选训练也使用 `python -m training` 入口、相同的模型工厂和训练/评测代码。运行 `python -m training prepare --output releases/expanded` 生成已解除依赖的配置和队列。此协议的 B/C 选型、FFN 延迟校准及条件机制仍按 `select-r1`、`calibrate-ffn` 和 `--include-mechanisms` 决定。用对应倍率的数据清单训练或评测 ×2/×3 模型，结果目录应含协议名及编号。上述 `runs/core/run.sh` 专用于当前预设的六组 ×4 实验。
