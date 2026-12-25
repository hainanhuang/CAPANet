# R2粗空间上下文参考实现

后续普通FFN容量与阶段末融合参照已完成合成检查，见 [参照说明](README-controls.md)。本页保留R2版本的接口和验证记录。

[r2_reference.py](../../sr_experiments/implementation/r2_reference.py)在R1共同骨架上加入每阶段粗描述和逐层Q/K引导，继承明确指定的R1-A/B/C或R0阶段/收缩配置。模型仍使用CPU/FP32合成正确性检查，默认r=2、d_c=24、g_init=0.1为可追溯调试起点；没有选择最终R1赢家或正式最优数值。

## 复跑与交付

从项目根目录运行：

```bash
/Users/bytedance/workspace/minimind/.venv/bin/python thesis/implementation/verify_r2_reference.py
```

验证器 [verify_r2_reference.py](../../sr_experiments/implementation/verify_r2_reference.py)保存 [七组机器报告](artifacts/r2_verification.json)、未训练调试检查点`artifacts/r2_debug.pt`和 [R2-A](r2_a_debug.json)/[R2-B](r2_b_debug.json)/[R2-C](r2_c_debug.json)配置。依赖同 [requirements.txt](requirements.txt)，检查点不纳入Git，可复跑生成。报告记录源码/配置哈希、独立输入随机流、分层量级和梯度。

R1原模块保持不变。共有层按相同名称派生的随机流初始化，新增粗参数使用独立角色流；粗末投影不按层内残差缩小，逐层标量初始化为logit(g_init)。默认R2包含276708个可训练参数，比同配置R1增加7572，等于3(2×48×24+9×24)+12；这不代表运行成本增加比例。

## 信息流与接口

粗分支顺序为右/下复制补齐到r的整倍数、平均池化、1×1压缩、粗深度卷积、精确GELU、1×1恢复、插值回补齐尺寸、左上裁剪，再沿通道RMS。每阶段仅生成一次T并保留连续梯度，细位置始终为HW。每层Q/K读取G=RMS(F)+sigmoid(a)T，V直接读取F；首层G也用于路由，后层只在当前候选内重新评分。

在本目录使用：

```python
import torch
from r2_reference import R2Config, R2Reference

model = R2Reference(R2Config.for_variant("R1-B"), allow_debug_centers=True)
output, trace = model(torch.rand(1, 3, 5, 7), diagnostics=True)
```

`trace`含每层候选、注意力、关系输入、门控、共享上下文及数值量级。它保存部分带梯度张量，验证完成后应释放，不作为部署缓存。诊断可用`disable_context=True`核对同权重中心的R1回退，或`gate_override=0.0`检查零乘法边界；二者只允许diagnostics且禁止统计收集，不能作为独立训练R1的替代比较。

中心的`bootstrap_centers`、`begin_update`、`finish_update`、`abort_update`与R1接口相同，见 [状态说明](README-progressive.md)。R2初始化从当前阶段粗生成器和首层门控形成的实际G中取有效方向；G近零时仅路由/统计回退U，Q/K仍使用G。当前阶段采样不依赖自身中心归属，较深阶段重新运行已建立的浅层。来源、采样身份、权重/输入指纹、粗参数和门控随检查点保存。

成功步仍由调用者明确告知。检查点只允许提交边界，包含完整R2配置/权重/中心/来源与随机状态，拒绝缺失粗权重、门控或中心；不含优化器状态。本轮没有AMP/DDP集成或正式训练来源。

## 已执行检查与限制

七组覆盖手写区域平均与半像素插值参照、共有权重和参数量、Q/K/V实际输入与共享T梯度、近零回退、多尺寸/多倍率/完整A/B/C实例、组合方向初始化/事务、保存恢复和全零输入。几何检查包含r=2/3及极小、非整除尺寸，确认直接插值到H/W会改变采样。式（4-9）的共享T与门控梯度公式也与自动微分核对，通过声明容差。

固定相同逐层候选的稀疏/显式掩码全网输出最大绝对差约1.19e-7，梯度最大差约7.45e-9；保存恢复输出差0。禁用粗路径后同权重R1输出逐元素一致，输入梯度差约4.66e-10，来自浮点累加路径差别，未声称跨计算图逐比特梯度一致。

回退检查既用诊断门控制造精确抵消，也用普通前向/初始化/统计接口注入受控抵消，确认Q/K不被回退U替换。多候选样本中粗生成器及门控梯度非零；零门控的粗梯度为零。一次合成SGD步骤只用于提交接口验证，没有开展正式训练。

全零1×1输入的输入梯度最大值仍约6.12×10¹²，有限性不等于稳定性。两类增量参照已有后续代码，真实训练来源、近零稳定性、质量/完整成本及端侧验证仍待完成。相应 [第4章4.1—4.6草稿](../chapters/04-粗尺度空间上下文引导的细粒度交互.md)只呈现方法定义、梯度推导与比较边界。

后续补证（2026-12-07）：[四类模型数值诊断](README-numerical.md)已完成1080条静态测量和360条短程Adam轨迹，区分黑图输入大梯度与参数零梯度；较大学习率的部分损失上升已保留，真实训练稳定性仍待核验。
