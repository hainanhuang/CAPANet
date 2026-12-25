# 方法 V1 的 R1-A FP32 参考实现

2026-12-06后续交付：R0/R1-A/B/C收缩与显式中心状态已在独立模块实现，八组检查与接口见 [收缩与中心状态说明](README-progressive.md)。本页保留R1-A最小版本的范围和复跑入口。

同日R2粗空间上下文参考实现及七组检查已交付，见 [R2说明](README-r2.md)。完整质量、稳定性和成本仍待真实验证。

普通FFN容量与阶段末融合参照也已完成合成检查，见 [参照说明](README-controls.md)。

本目录对应 [R1 最小参考实现任务包](../plan/task-packets/r1-reference-implementation.md)，实现 [方法 V1](../plan/方法方案V1.md)中的共同骨架和无收缩 R1-A。使用合成 RGB[0,1] 输入与合法临时单位中心，检查算法和连续数值路径。实现独立于原有工程，无旧权重依赖。

## 当前交付

- [r1_reference.py](../../sr_experiments/implementation/r1_reference.py)：阶段路由、逐图候选、每层注意力/局部/FFN、倍率头，以及显式调试检查点。
- [r1_a_debug.json](r1_a_debug.json)：×4、48 通道、12 层、4 头、FFN 96、16 中心、B=32、h=8、3×4 阶段，无收缩；包括数值、初始化及随机流约定。
- [verify_r1_reference.py](../../sr_experiments/implementation/verify_r1_reference.py)：六组可复跑检查；显式稠密掩码参照使用相同候选身份，核对输出及反向。
- [机器可读报告](artifacts/r1_a_verification.json)：环境、配置、源码哈希、人工样本、分层量级与梯度、误差及状态检查。

## 复跑

在项目根目录执行，所用现有环境为 Python 3.9.6 / PyTorch 2.8.0：

```bash
/Users/bytedance/workspace/minimind/.venv/bin/python thesis/implementation/verify_r1_reference.py
```

其他环境按 [requirements.txt](requirements.txt) 准备 PyTorch 后，可用自己的 `python` 执行相同命令。参考后端明确限定 CPU/FP32，单线程、确定性算法、关闭 TF32 和 autocast；结果没有跨平台逐比特保证。验证器会刷新 `artifacts/r1_a_verification.json` 和 `artifacts/r1_a_debug.pt`。后者是未训练的调试状态文件，已从 Git 排除，可由上述命令重新生成。

最小调用：

```python
import torch
from r1_reference import R1AReference, R1Config

config = R1Config.read("r1_a_debug.json")
model = R1AReference(config, allow_debug_centers=True).eval()
with torch.no_grad():
    sr = model(torch.rand(1, 3, 7, 9))  # (1, 3, 28, 36)
model.save_checkpoint("r1_a_debug.pt")
restored = R1AReference.load_checkpoint("r1_a_debug.pt", allow_debug_centers=True)
```

Python 示例在本目录下运行。默认构造/加载拒绝未显式允许的临时中心；缺少中心、启动标记或完整配置的检查点会报错。`train()` 仅切换 PyTorch 模式，不启用尚未实现的中心维护，不能把此接口当作完整训练流程。

## 实例与验证范围

本次沿用 V1 的精确 GELU、复制卷积边界、无偏置/无 dropout/无位置嵌入，RMS ε=1e-6、方向阈值 τ=1e-6。β=0.99 仅作为未来维护的配置字段保存，本轮没有 EMA。权重为显式 fan-in 均匀初始化；只有局部卷积、注意力输出投影和 FFN 第二投影在初始化时乘 0.1，运行时不额外缩放。权重/中心采用独立、按稳定角色名称派生的 CPU 随机流，生成器状态随检查点保存。

已检查 1×1、窄高图、非整除尺寸、两张图的批处理及 33×35 输入；实际最大候选数达到 48。人工路由样本覆盖中心/排序同分、负得分、无方向、阈值、填充、原身份映射与异常值。全部层的多候选反向有有限、非零参数梯度；单候选 Q/K 零梯度作为正确边界单独检查。

模型有 269,136 个可训练参数、2,304 个中心浮点状态及 3 个启动标记。参数数与 V1 解析式相符。具体误差和每层量级以报告为准；数值容差只服务于此次 FP32 算术参照。

全零1×1输入的输出和反向均有限，但以 `(output-0.5).square().mean()` 为诊断损失时，输入梯度最大绝对值约为6.12×10¹²。这与重复RMS在零点的导数相符，已列入报告；合成正确性不代表训练稳定，正式训练前须继续核查近零输入与特征。

本文件对应的R1-A模块使用Python组织和填充gather，执行全面有限值检查，适合核对行为。B/C收缩、显式中心接口、R2与两类参照已在后续模块实现并用合成来源检查；真实训练来源和正式协议仍待落实。当前没有训练质量、加速、内存优化或手机运行结论；后续状态以 [执行入口](../plan/下一步执行清单.md)为准。
