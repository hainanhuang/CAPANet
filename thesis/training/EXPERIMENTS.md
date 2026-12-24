# 正式实验运行入口

## 当前六组核心实验

`P-3090-core-v1` 固定用 R1-B（ρ=0.75）作为 R2、FFN、Fuse 的载体。普通 FFN 从 96 增宽到 103，解析新增参数约 8,064，与 R2 约 7,572 的增量接近。两者的实际延迟与显存分别测量。粗分支采用 r=2、d_c=24，R2 门控和 Fuse 融合系数均从 0.1 起步。这些配置在查看结果前固定。

在 RTX 3090 上将 `your_gpu_package:build_model` 换为已验证的 GPU 工厂，使用同一份 ×4 数据清单。示例从保守的单样本微批量起步，累积至有效 batch 64。以下训练命令以 TR01 为例，依次替换 `run` 为 TR02、TR03、TR05、TR06、TR07，各用独立目录。

```bash
python -m thesis.training prepare-core --output releases/core-v1 --factory your_gpu_package:build_model
run=TR01
python -m thesis.training train --config "releases/core-v1/$run.json" --manifest pairs.csv --data-root /data --device cuda --output "runs/P-3090-core-v1/$run/attempt01" --allow-formal
```

六组沿用下文的共同训练配方，在最终 250K 步取权重。DIV2K 验证曲线、逐图评价和原始时序随运行目录保存。[核心结果 CSV](../plan/experiments/完整模板/01_核心实验结果.csv) 只填以下两类结果。

- 五库质量：对同一最终权重运行 `evaluate --split test`，分别填写 Set5、Set14、BSD100、Urban100、Manga109 的完整逐图 Y-PSNR / Y-SSIM 均值，预期图数依次为 5、14、100、100、109。缺图时保留日志，汇总格留空。
- GPU 成本：运行 `benchmark --split val --dataset DIV2K --patch-size 128`，统一 RTX 3090、FP32、TF32 关闭、batch 1、LR 128×128、同一面板。每图预热 20 次，测 3 个窗口，每窗口 100 次。填写可训练参数个数、同步完整前向平均毫秒、峰值 allocated 字节除以 1,048,576 后的 MiB。最后一列附对应 run 目录。

后三组分别独立训练，R1-B 的比较结果直接引用 TR03。该批次支持单种子 ×4 的内部比较。跨种子、跨倍率、外部比较、端侧性能及按延迟校准宽度可按需进入下列扩展协议。

## 原 26 次训练扩展协议

2026-12-10发布：`P-3090-source-v1`。作者已确认可以运行真实实验，当前文件负责说明配置和批次执行。程序检查使用CPU小型配对图，实际3090质量/速度由运行记录给出。

## 固定配方

每个run独立从头训练250000次成功更新，LR64×64、有效batch64、RGB平均L1、Adam(lr=2e-4, betas=0.9/0.99, eps=1e-8, weight_decay=0)，FP32且关闭TF32。完成125000/200000/225000/237500次更新后，下一步学习率乘0.5。每2500步验证，主结果取最终250K。中心每成功更新提交一次，梯度累积期间固定。

验证点会写完整恢复状态；新发布配置使用`anchors_and_latest`保留初始、每25000步、最终及最近已验证检查点。程序仅清理本session新生成且验证成功的非锚点旧文件，逐图CSV及SHA、清理日志保留；跨session/未知/未验证文件不自动删除。中途暂停的最新点仍保留。需要每个验证权重都永久保留时，应另发布协议，不能在原配置续训时改策略。

## 第一步：发布本机配置

从仓库根运行，下列`microbatch=1`是保守默认，可替换为你已验证可行的1/2/4/8/16/32/64，自动累积至64。对照组共用同一microbatch。配置发布目录须为空，重复发布用新目录。

```bash
python -m thesis.training prepare --output releases/p3090-v1 --microbatch 1
```

`queue.json`列出26个run的配置状态。首批生成TR01—TR04；其余run会列出所需选择/校准记录，条件机制需显式`--include-mechanisms`。不会把未知R1-S或FFN宽度写成默认赢家。run编号不是严格队列顺序；推荐核心R1→选择→成本校准→核心R2→TR26→TR24/TR25→重复/多倍率。

默认工厂仍使用仓库CPU参考接口，部署时接入已经验证的GPU工厂：

```bash
python -m thesis.training prepare --output releases/p3090-gpu-v1 --microbatch 1 --factory your_gpu_package:build_model
```

`factory(model_spec, run_seed)`需支持R0/R1-A/B/C、R2、FFN、Fuse、R1-fixed-ranking及stage_lengths/倍率字段，遵守 [模型接口](model.py)。这里只定义接入点，不自动转换GPU内核。参考模型及原CPU设备检查保留。所有后续发布沿用同工厂和microbatch，依赖记录会核对它们。数据根目录在运行时传入，不写进通用配置。

GPU实现跨多个源码文件时，各模型实例还需提供相同的`experiment_source_files`路径列表，包含全部变体、辅助函数和GPU内核来源文件。工厂自身源码自动登记，已发现的非第三方模块定义文件必须包含在声明清单中；该清单保证R1选择与R2校准核对的是同一份完整实现版本，不能只声明当前实例文件。文件路径在目标机可读即可，程序记录内容SHA，默认参考实现已有固定依赖清单。

## 第二步：R1四组正式训练

按 [数据清单说明](README.md#建立数据清单)建立DIV2K train/val和最终测试清单。×4所有相关比较用同一个逻辑清单；训练器会拒绝跨划分完全相同图像。每run使用独立空目录：

```bash
python -m thesis.training train --config releases/p3090-v1/TR01.json --manifest pairs.csv --data-root /data --device cuda --output runs/P-3090-source-v1/TR01/attempt01 --allow-formal
```

依次替换TR01为TR02、TR03、TR04。`--allow-formal`为防止误启动的CLI开关，作者已授权配方实施，不表示还需重复进行参数问答。实际formal启动会核对发布配方、目录中的run身份和依赖来源。

恢复时使用原配置和最后完整检查点，不能换总步数/调度/模型/源码：

```bash
python -m thesis.training train --config releases/p3090-v1/TR01.json --manifest pairs.csv --data-root /data --device cuda --output runs/P-3090-source-v1/TR01/attempt01 --resume runs/P-3090-source-v1/TR01/attempt01/checkpoints/step_00025000.pt --allow-formal
```

若日志已超过所选检查点或存在失败尾记录，改为新attempt输出目录，保留旧证据。只有与对应运行同版本的源码才可严格恢复；旧pilot/旧500K文件与本次新发布协议不能拼接。

## 第三步：记录R1-S选择

TR03/TR04最终验证会生成`evaluations/val/step_00250000/evaluation.json`。用各自最终checkpoint在同一DIV2K验证面板上计时；正式面板为LR128、batch1、FP32/TF32off、20预热/100测量/3窗口，保持相同硬件/运行条件：

```bash
python -m thesis.training benchmark --checkpoint runs/P-3090-source-v1/TR03/attempt01/checkpoints/step_00250000.pt --manifest pairs.csv --data-root /data --split val --dataset DIV2K --device cuda --patch-size 128 --output runs/P-3090-source-v1/TR03/attempt01/benchmarks/selection
python -m thesis.training benchmark --checkpoint runs/P-3090-source-v1/TR04/attempt01/checkpoints/step_00250000.pt --manifest pairs.csv --data-root /data --split val --dataset DIV2K --device cuda --patch-size 128 --output runs/P-3090-source-v1/TR04/attempt01/benchmarks/selection
python -m thesis.training select-r1 --evaluations runs/P-3090-source-v1/TR03/attempt01/evaluations/val/step_00250000/evaluation.json runs/P-3090-source-v1/TR04/attempt01/evaluations/val/step_00250000/evaluation.json --benchmarks runs/P-3090-source-v1/TR03/attempt01/benchmarks/selection/benchmark.json runs/P-3090-source-v1/TR04/attempt01/benchmarks/selection/benchmark.json --output decisions/r1_selection.json
```

程序从逐图/逐次原始记录重算，要求完整100张DIV2K验证图、相同协议/种子/最终步和匹配的checkpoint。规则：B/C中验证Y-PSNR较高者，精确同值时完整延迟较低者，再按名称排序。两者结果均保存；载体选择不代表全面优势。测试集、失败面板、缺图及pilot不能解除正式实验依赖。

## 第四步：FFN成本校准与后续配置

读取选择文件的`selected_variant`，将下方`selected_config.json`替换为获选TR03或TR04的原配置路径：

```bash
python -m thesis.training calibrate-ffn --selection decisions/r1_selection.json --config releases/p3090-v1/selected_config.json --manifest pairs.csv --data-root /data --device cuda --output decisions/cost_calibration
python -m thesis.training prepare --selection decisions/r1_selection.json --calibration decisions/cost_calibration/calibration.json --include-mechanisms --microbatch 1 --output releases/p3090-v1-resolved
```

使用自定义GPU工厂时，第二条还需传入首批相同`--factory`。校准独立从头初始化R2/Fuse/FFN(98/100/103/104/112)，用训练图参考启动中心，在固定验证图面板上只做前向测速；不加载训练后的R1权重。保留全部初始化、中心、配置、逐次时序及来源哈希。选与R2同步完整wall延迟距离最近的FFN宽度；完全同距取较小值，训练后需重测实际成本。

解析后生成完整26份配置。TR05/06/07训练R2/FFN/Fuse；TR26为固定首层排名，TR24/25为无收缩L2/L6；TR08—19为六个关键配置的3408/3409；TR20—23为R1-S/R2在×2/×3各一个种子。固定首层排名只改变选择信息更新，每层当前Q/K/V及softmax仍重新计算。机制3项按保留主张启用；不启用时记录为未纳入研究，不能用其他实验替代相应结论。

## 每个run的收尾

冻结配置、预算及检查点选择后，运行`evaluate --split test`逐图评价五库，运行`benchmark`保留完整成本、`diagnose`保存候选和粗分支幅值/门控；训练日志的诊断步另存粗分支/门控/FFN梯度范数。最后用`summarize`生成质量、种子波动、成对差及训练曲线数据。参考 [通用CLI示例](README.md#评测成本与候选诊断)。

配置发布不等于实验完成。外部方法权重与评价口径、实际GPU效率、导出与一加Ace 3仍按专项方案运行，不包含在26个训练run的配置生成中。
