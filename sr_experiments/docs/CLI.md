# 训练、评测和汇总命令参考

从 `sr_experiments/` 项目根目录运行以下命令。当前六组实验的启动方式见[项目首页](../README.md)，原 26 项候选训练的依赖及批次见[扩展实验协议](EXPERIMENTS.md)。

## 建立数据清单

数据可在任意目录；CLI接受数据根路径，运行时用它解析相对路径。清单字段至少为`image_id,dataset_id,split,scale,lr_path,hr_path`。split为train/val/test；hash字段可由扫描自动填入。以下目录只是示例布局，需要按现有目录替换；程序不自动下载或生成BI退化。

```bash
python -m training scan --hr-dir /data/DIV2K_train_HR --lr-dir /data/DIV2K_train_LR_bicubic/X4 --dataset DIV2K --split train --scale 4 --lr-suffix x4 --data-root /data --output pairs_x4.csv
python -m training scan --hr-dir /data/DIV2K_valid_HR --lr-dir /data/DIV2K_valid_LR_bicubic/X4 --dataset DIV2K --split val --scale 4 --lr-suffix x4 --data-root /data --output pairs_x4.csv --append
python -m training check-data --manifest pairs_x4.csv --data-root /data --output data_check.json
```

测试集可以用同一`scan --append`方式按真实目录加入，也可维护独立测试清单。独立评测清单仍会与checkpoint保存的训练身份和HR像素哈希核对，拒绝训练图改名后充当测试图。官方DIV2K常见LR后缀为`x4`，其它数据按实际文件名设置`--lr-suffix`，默认空。发现缺图、多图、重复身份、非RGB8bit、尺寸不严格匹配或跨划分完全相同HR内容会拒绝；不隐式缩放/裁图来凑配对。不支持的灰度/调色板图需要事先明确转换并登记来源，不能静默改变原始输入。

清单身份基于逻辑ID、内容和划分，根路径迁移不会改变指纹。读取时再次检查文件大小/mtime及哈希变化；训练原图经过改动会报错。全图读取/同步采样是首版确定性实现，没有多worker预取；后续提速需保留裁剪序列和恢复语义。

## 训练和恢复

```bash
python -m training train --config configs/pilot/r1_b_x4.json --manifest pairs_x4.csv --data-root /data --device cpu --output runs/pilot/TR03/attempt01
```

首轮R0/A/B/C使用对应配置和独立输出目录。新run先用训练ID排序前32张的中央裁剪建立中心，记录输入/权重指纹；有效参考不足以替换所有临时中心时拒绝，不从验证集补样本。模型处于train模式，所有微批次损失按实际样本数/有效batch加权，成功优化后中心/调度各提交一次。首版只实现单设备FP32，不含AMP/DDP，optimizer有限性失败会停止并保留失败记录。

为了检查恢复，可先在原预算中暂停：

```bash
python -m training train --config configs/pilot/r1_b_x4.json --manifest pairs_x4.csv --data-root /data --device cpu --output runs/pilot/TR03/attempt01 --stop-after 1000
python -m training train --config configs/pilot/r1_b_x4.json --manifest pairs_x4.csv --data-root /data --device cpu --output runs/pilot/TR03/attempt01 --resume runs/pilot/TR03/attempt01/checkpoints/step_00001000.pt
```

完整检查点在无pending的提交边界原子保存，包含权重、中心来源/状态、Adam一二阶状态、cosine/MultiStep类型及完整调度元信息、Python/NumPy/torch/各CUDA随机状态、专用数据采样随机状态及样本/步数。新进程恢复时校验配置、数据指纹、模型/流水线源码、设备类型及PyTorch/平台/线程/精度运行签名；不允许改变协议或用新的调度周期拼接旧训练。每个session另存环境与数据清单，根目录文件指向最新会话，旧来源记录保留。

同目录恢复只允许日志不超出所选检查点且无失败尾记录。意外中断留下更晚日志、或发生失败时，使用新attempt目录恢复最后完整检查点，保留原attempt证据。汇总时明确选择有效attempt，不把多次重跑当作多个独立种子。模型在失败后禁止继续原地step或保存当前状态；优化器后失败只保证中心/调度不提交，已改动参数必须从上个完整checkpoint恢复，不宣称内存原子回滚。

## 评测、成本与候选诊断

```bash
python -m training evaluate --checkpoint runs/pilot/TR03/attempt01/checkpoints/step_00002000.pt --manifest pairs_x4.csv --data-root /data --split val --device cpu --output runs/pilot/TR03/attempt01/evaluations/manual_val --save-images
python -m training benchmark --checkpoint runs/pilot/TR03/attempt01/checkpoints/step_00002000.pt --manifest pairs_x4.csv --data-root /data --split val --device cpu --patch-size 128 --output runs/pilot/TR03/attempt01/benchmarks/lr128
python -m training diagnose --checkpoint runs/pilot/TR03/attempt01/checkpoints/step_00002000.pt --manifest pairs_x4.csv --data-root /data --split val --device cpu --patch-size 32 --output runs/pilot/TR03/attempt01/diagnostics/lr32
```

正式最终测试将`--split val`改为`--split test`，可用`--dataset Set5`限制数据集；不要用最终测试反向选配置。评测默认整图，不自动tile、resize或跳过难图；按量化RGB→Y、倍率裁边、PSNR峰值255、11×11高斯valid SSIM计算。逐图结果和失败均落盘，部分失败标incomplete并返回非零退出码，不将部分均值冒称完整数据集结果。冻结检查保证eval不修改中心/模型状态，退出后恢复原训练模式。

benchmark固定中央真实裁剪，默认20预热/100次/3窗口，记录每次同步wall time与CUDA event时间，关闭trace；显存和全部buffer字节单列。`complexity.json`分别记录Conv/Linear、实际有效及padding后的QK/AV交互、方向与中心点积的MACs和相应合计；排序/筛选、softmax、RMS、gather等未按MAC计入，不能把合计称完整FLOPs或执行成本。完整延迟覆盖实际forward。训练日志的duration_wall_s另为当前训练器的完整步耗时，包含数据读取、数值有限性和状态成功检测；这些检查可能造成CUDA同步，不称纯GPU核耗时或优化后速度。诊断单独保存候选原身份、真实容量和阶段/层索引，不混入计时。

## 结果汇总

```bash
python -m training summarize --runs runs/pilot/TR01/attempt01 runs/pilot/TR02/attempt01 runs/pilot/TR03/attempt01 runs/pilot/TR04/attempt01 --output reports/r1_pilot
```

汇总从`per_image.csv`重算质量，不信任手工汇总值；生成逐run表、跨种子均值/标准差、同种子成对差、训练曲线CSV和计时表及Markdown索引。不同协议、数据面板、倍率、评测版本及训练步数分别分组；不完整结果不混入完整均值；同模型/种子/比较步出现不同重跑checkpoint须显式选择，不把它们当独立种子。训练过程曲线与最终表同时保留，统计程序不替用户自动判断创新成立。

首版输出曲线数据CSV，不自动生成正式论文图；需基于真实实验结果再按图表规范绘制。测试fixture只检查工程链路，不放入论文结果或把pilot表冒称正式效果。

正式配置的checkpoint保留策略见 [逐批入口](EXPERIMENTS.md#固定配方)，每2500步验证记录永久保留，只有本session已完成验证且非25K锚点的旧checkpoint可由已声明策略清理。R2/Fuse诊断另输出`branch_diagnostics.jsonl`，不混入延迟计时。

## 本地验证

```bash
python -m unittest discover -s training/tests -v
python -m training --help
```

检查包含严格配对/泄漏、独立采样流、四R1训练与验证、连续运行对新进程恢复、梯度累积、失败不提交、配置/源码恢复拒绝、指标独立公式、缺图/重复/不同协议汇总、CPU端到端评测/计时。设备接口与这些本地测试保持区分：本轮没有3090实测速率、正式训练质量、完整优化内核、AMP或DDP验收。
