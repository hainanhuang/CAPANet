# 普通FFN容量与阶段末融合参照

[control_references.py](../../sr_experiments/implementation/control_references.py)补齐已接受的R1-FFN和R1-Fuse定义，与R1、R2形成四类参考实现。它们继承明确指定的R0/A/B/C配置，当前仅使用合成输入、CPU/FP32核对数学行为，不代表质量比较或预算已匹配。

## 复跑与实例

在项目根目录执行：

```bash
/Users/bytedance/workspace/minimind/.venv/bin/python thesis/implementation/verify_control_references.py
```

验证器保存 [五组报告](artifacts/control_verification.json)、[FFN Δm=2](control_ffn_d2_debug.json)、[FFN Δm=7](control_ffn_d7_debug.json)、[Fuse](control_fuse_debug.json)配置及两个调试检查点。权重文件在`artifacts`下排除于Git，可由命令重新生成；环境依赖同 [requirements.txt](requirements.txt)。

| 模型实例 | 可训练参数 | 相对R1增量 | 本次用途 |
| --- | ---: | ---: | --- |
| R1共同配置 | 269136 | 0 | 基本参照 |
| FFN m=98、Δm=2 | 271440 | 2304 | 合法宽度与公式检查 |
| FFN m=103、Δm=7 | 277200 | 8064 | 不同增宽量的初始化/形状检查 |
| Fuse r=2、d_c=24 | 276699 | 7563 | 阶段末融合规则检查 |
| R2同粗配置 | 276708 | 7572 | 已有完整关系引导定义 |

Δm=2/7只是调试值，未做延迟或完整成本校准。Fuse的b_init=0.1是独立字段，不绑定R2的g_init。参数接近不说明MACs、内存或延迟接近，当前没有训练效果排名。

## 方法与状态接口

FFN只改变每层两次前馈投影的中间宽度，配置同时记录`base_ffn_dim`、`delta_m`与最终`ffn_dim`，三者不一致会拒绝。共同形状参数保持同角色初值；改变形状的矩阵按实际fan-in重新采样，第二投影使用新中间宽度。前向和中心规则直接复用R1，不增加粗分支或门控。

Fuse在阶段入口用与R2同构的`CoarseContext`生成T，完整执行该阶段所有R1层后再加sigmoid(eta_s)T。末阶段同样融合，其结果再进入共同主干融合卷积和重建头。每阶段只有一个融合标量，没有R2逐层Q/K门控。本阶段Q/K仍为RMS(F)，V为F，路由为细方向；浅层融合会影响下一阶段的入口及中心来源。

在本目录可构造：

```python
from control_references import (
    R1FFNConfig, R1FFNReference, R1FuseConfig, R1FuseReference,
)

ffn = R1FFNReference(
    R1FFNConfig.for_variant("R1-B", base_ffn_dim=96, delta_m=2),
    allow_debug_centers=True,
)
fuse = R1FuseReference(
    R1FuseConfig.for_variant("R1-B", b_init=0.1),
    allow_debug_centers=True,
)
```

普通前向、`diagnostics=True`、固定逐层候选的显式掩码参照及中心事务接口沿用 [R1说明](README-progressive.md)。Fuse的trace额外包含阶段入口、T、融合前后出口和系数。`disable_fusion=True`和`b_override=0.0`仅用于诊断，禁止收集统计；关闭训练后分支不等于独立训练R1。

bootstrap仍按R1实际细方向。Fuse更深入口重新运行已建立浅层及其融合；当前阶段中心建立不调用当前粗生成器。成功/失败提交、事件去重及未提交保存拒绝均保留。完整检查点保存最终配置、FFN基准/增宽元信息或粗参数/融合标量、中心来源与随机流，加载时拒绝缺失字段。当前没有完整优化器恢复或AMP/DDP集成。

## 已执行检查与边界

五组检查包含参数/初始化、融合时序、固定同候选输出与梯度参照、真实来源方向的合成bootstrap及事务/恢复、多尺寸倍率和零输入。FFN与相同最终宽度R1输出和输入梯度逐元素相同；Fuse的独立逐阶段递推输出差0，hooks验证当前T不进入本阶段路由/QK或提前更新，末阶段融合确实传入共同融合卷积。式（4-16）的T梯度误差0、标量梯度误差约2.33e-10。

两类与固定候选显式参照的输出最大误差均约1.19e-7；梯度最大误差FFN约7.45e-9、Fuse约1.49e-8。bootstrap浅层失败回滚、当前Fuse粗生成器独立性、诊断不污染pending、每类一次合成SGD提交接口、保存恢复差0及缺字段拒绝均已检查。正式训练来源仍未取得。

全零1×1输入梯度有限，但FFN Δm=2约1.91×10¹³、Fuse约6.12×10¹²。这是指定初始化/损失下的输入敏感性诊断，不直接等同参数训练发散，也不证明稳定；下一阶段须将输入梯度和参数优化行为分开核查。上述模型含Python循环与全面检查，不提供性能结论。

第4章4.6已同步补充fan-in、Fuse中心来源和连续梯度，见 [方法草稿](../chapters/04-粗尺度空间上下文引导的细粒度交互.md)。下一阶段为 [正式实验前准备](../plan/task-packets/pretraining-readiness.md)：先核对数值、真实数据/资源和协议，结果章节仍等待实际实验。

后续补证（2026-12-07）：[四类模型数值诊断](README-numerical.md)已完成1080条静态测量和360条短程Adam轨迹，区分黑图输入大梯度与参数零梯度；较大学习率的部分损失上升已保留，真实训练稳定性仍待核验。
