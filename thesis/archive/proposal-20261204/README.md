# 开题版本资料快照

归档编号：`proposal-20261204`。保存日期：2026-12-04。用途：内部留档、备查与资料追溯。

作者已明确：这些旧成果不安排进入最终毕业论文的前期研究基础、方案演进、综合比较或附录，也不为留档增加旧模型复测、新旧模型比较或补训任务。当前论文继续围绕R1/R2及其自身证据组织。

## 版本含义

本目录保存归档时工作区中与开题相关的文件副本，原目录保持不动。它不是经核实的“开题当天代码发布版”：现有材料之间的历史对应关系、每张结果表实际使用的代码/配置/检查点仍未核验。文件名中的日期是归档日期，不是开题日期或训练日期。

Git上下文见 [git-context.json](git-context.json)。HEAD仅作为来源背景；以 [manifest.json](manifest.json)登记的实际工作区文件字节为快照依据。哈希校验能够验证保存完整性，不能证明实验结果已经复现或表内数据全部核验。

## 已收录材料

`snapshot/`保留原相对目录结构，使开题报告中的配图链接继续对应同一份归档图片。

| 材料 | 入口 | 追溯范围 |
| --- | --- | --- |
| 开题报告与答辩PPT | [开题报告](snapshot/proposal/开题报告.md)、[答辩PPT](snapshot/proposal/开题答辩PPT.pptx) | 文件副本，不表示与提交给学校的最终版逐项比对过 |
| 方法设计与研究说明 | [方法说明](snapshot/research/method/三大模块详解.md) | 归档原文，不修订历史表述 |
| 实验结果、设计与流程 | [结果记录](snapshot/research/experiments/实验结果.md)、[实验设计](snapshot/research/experiments/实验设计.md)、[流程](snapshot/research/experiments/全流程.md) | 结果表与计划文字原样保存；未补造对应运行日志 |
| 模型代码、依赖声明与测试 | [代码说明](snapshot/CAPANet/README.md)、[架构](snapshot/CAPANet/basicsr/archs/capanet_arch.py)、[requirements](snapshot/CAPANet/requirements.txt) | 保存实际文件；未运行、未保证历史环境重建 |
| 训练与测试配置 | [×2训练](snapshot/CAPANet/options/train/train_CAPANet_x2_scratch.yml)、[×3训练](snapshot/CAPANet/options/train/train_CAPANet_x3_finetune.yml)、[×4训练](snapshot/CAPANet/options/train/train_CAPANet_x4_finetune.yml) | 配置原样保存；文件名或路径不证明某次训练实际采用了该配置 |
| 可编辑图源及导出图 | [配图说明](snapshot/assets/figures/README.md) | Draw.io、SVG、PNG及已有幻灯片提取图 |
| 文献与阅读笔记 | [CATANet原文](snapshot/references/papers/CATANet.pdf)、[基线数据笔记](snapshot/references/notes/Baseline实验数据.md) | 第三方资料与本人结果分开保存，旧笔记可能保留已发现的元信息错误 |
| 历史技术诊断 | [ONNX原始记录](snapshot/thesis/archive/legacy-evidence/onnx_probe_20261126.json) | 旧模型随机权重诊断；不属于训练质量或真机验证 |

具体文件、原路径、字节数和SHA-256逐项列于manifest。Python缓存、系统元文件等排除项也在其中登记；没有复制Git仓库、编辑器状态或凭据目录。

## 未收录与未建立的对应关系

- **训练权重：未收录。** 作者已说明有权重，但本次归档源目录中没有找到模型检查点；未索取或假设外部路径。
- **原始训练/评价日志、逐图结果、优化器状态：未收录。** 结果Markdown中存在数值，不等于原始运行材料已齐全。
- **训练时的完整环境与代码版本：未建立。** 已保存依赖声明和当前Git背景，但不能据此认定历史运行版本。
- **各结果行到具体运行的映射：未核验。** 现阶段可以追溯到保存下来的结果文件，尚不能完整追溯到每次训练运行。

以上缺口不影响保存现有材料，也不触发论文实验任务。若以后专门补充留档，新增带日期的补充包及来源/哈希/对应记录，保留本快照和缺口记录，不覆盖或改写为当时已收录。

## 完整性校验

在仓库根目录运行：

```bash
python3 thesis/archive/proposal-20261204/verify_archive.py
```

该命令检查归档元文件及全部快照文件的大小、SHA-256和清单覆盖。归档可单独复制保存，默认检查不依赖原工作区。

如需比较原目录是否仍与快照相同：

```bash
python3 thesis/archive/proposal-20261204/verify_archive.py --source-root /path/to/CAPANet-workspace
```

原目录以后可以正常迭代；来源比较出现差异不意味着已保存的快照损坏。`seal.json`记录元文件摘要，是完整性校验索引，不是数字签名或外部时间认证。
