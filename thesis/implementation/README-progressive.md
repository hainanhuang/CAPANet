# R1 收缩与中心状态参考实现

后续R2参考实现已交付，见 [R2说明](README-r2.md)；本页保留R1版本接口与证据边界。

[r1_progressive.py](../../sr_experiments/implementation/r1_progressive.py)在独立模块中实现R0、R1-A/B/C的共同前向、渐进选择及中心状态接口，复用[R1-A基础算子](../../sr_experiments/implementation/r1_reference.py)。本轮只以合成输入验证CPU/FP32正确性；原有R1-A代码和验证报告保留，新增A路径与其输出和输入梯度逐元素一致。

## 运行与配置

在项目根目录执行：

```bash
/Users/bytedance/workspace/minimind/.venv/bin/python thesis/implementation/verify_r1_progressive.py
```

环境为Python3.9.6、PyTorch2.8.0，依赖同 [requirements.txt](requirements.txt)。验证器执行八组检查，并保存 [机器报告](artifacts/r1_progressive_verification.json)、未训练的合成中心检查点 `artifacts/r1_progressive_debug.pt` 及四份显式配置：[R0](r0_progressive_debug.json)、[R1-A](r1_a_progressive_debug.json)、[R1-B](r1_b_progressive_debug.json)、[R1-C](r1_c_progressive_debug.json)。权重文件排除于Git，可复跑生成。默认配置为×4、48通道、12层；小规模状态测试使用另行声明的8通道配置。

本次实际覆盖M=48的B序列48→36→27→21及C序列48→24→12→12，分别每阶段选择3次和2次。选择按各头softmax平均分排名，完全同分按原身份，保留后按阶段顺序存储；当前层始终用当前完整候选聚合。阶段刷新重建初始范围，R0每层刷新。参照比较固定相同逐层候选，稀疏与显式掩码的全网输出误差分别约2.98e-7和3.58e-7，最大梯度误差约5.59e-9。

## 中心接口

```python
import torch
from r1_progressive import R1ProgressiveConfig, R1ProgressiveReference

model = R1ProgressiveReference(
    R1ProgressiveConfig.for_variant("R1-B"), allow_debug_centers=True
)
references = [("synthetic:sample-0/full/identity", torch.rand(1, 3, 5, 7))]
model.bootstrap_centers(
    references, source="debug-synthetic",
    manifest={"purpose": "synthetic correctness", "preprocessing": "RGB [0,1]"},
    seed=610605,
)
sr = model(torch.rand(1, 3, 5, 7))
```

在本目录运行上述示例。初始化按浅到深重算参考入口，当前阶段入口不依赖其尚未建立的归属。记录输入/权重哈希、样本与token身份、抽样随机状态及不足P时的保留原因；发生后续阶段失败会回滚。`debug-synthetic`来源保持调试标签。真实训练参考清单尚未取得，`train-reference`接口虽有来源字段校验，但本轮不宣称真实数据初始化已验收。

普通前向不维护中心。需要维护的训练调用采用下面的显式顺序：

```python
model.train()
model.begin_update("attempt-unique-id")
try:
    # 每个微批次有独立事件ID；同事件的重计算复用同一个ID。
    output = model(image, collect_event="microbatch-0")
    loss = loss_fn(output, target)
    loss.backward()
    optimizer.step()
    model.finish_update(success=True, backward_complete=True)
except Exception:
    model.abort_update()
    raise
```

这是接口顺序示例，`image/target/loss_fn/optimizer`由正式训练循环提供。调用者负责确认优化器确实成功更新；`finish_update`不自动判断AMP跳步，也不替代优化器自身的异常恢复。失败或跳过更新应调用 `finish_update(success=False)` 或 `abort_update()`。当前没有DDP统计汇总、AMP集成或完整优化器断点续训。

统计按向量和与int64计数累积，同事件不重复计数，不同事件和图像槽位分别计数。均值不在EMA前单位化；空统计、近零均值与合成向量抵消各自保持旧中心。一个周期内固定中心，所有阶段更新计算通过后才提交。诊断和推理不污染待提交统计，接口拒绝其显式收集请求。

保存只允许完整提交边界。检查点包含模型配置、权重、中心、启动来源、初始化/抽样随机状态和提交计数，不含优化器状态；恢复时拒绝缺失身份、来源、形状/精度不符等情况。合成或临时中心加载必须显式 `allow_debug_centers=True`，不得当作训练后权重。

## 实际验证与限制

八组检查覆盖候选规则、A精确回归、B/C实际收缩与前向/梯度参照、EMA边界、中心事务、多尺寸/倍率/批内独立及零输入、初始化和检查点。事务检查包含不同大小[2,1]微批次分别反向与合并批次的统计/梯度比较，以及真实activation checkpoint产生两次前向时的事件去重。本轮执行过一次合成SGD优化步，用于检查提交接口衔接；没有启动正式训练。

×2/×3/×4及极小/非整除尺寸在小配置上通过检查，完整48通道配置的B/C前向与反向也已运行。全零1×1输入在完整B/C模型中的输入梯度最大绝对值均约6.12×10¹²，仍是后续稳定性风险；本轮没有更改RMS公式或声称已解决。

本实现含Python循环、填充gather和全面检查，不提供效率结论。R2及 [两类增量参照](README-controls.md)已有后续参考代码；实际训练参考数据、训练稳定性、质量/完整成本和端侧验证仍待执行。相应方法正文已有 [第3章3.1—3.7草稿](../chapters/03-阶段式内容路由与渐进交互选择.md)，正文的定义不等于训练结论。

后续补证（2026-12-07）：[四类模型数值诊断](README-numerical.md)已完成1080条静态测量和360条短程Adam轨迹，区分黑图输入大梯度与参数零梯度；较大学习率的部分损失上升已保留，真实训练稳定性仍待核验。
