# 正式实验配置实施

日期：2026-12-10。阶段S3实现、S5验证。作者确认无额外时间/算力约束及须保留的正式运行，授权继续完成配置落地。

## 范围与规则

采用来源报告建议：250K成功更新、有效batch64、LR64、Adam/L1、初始2e-4、MultiStep在125K/200K/225K/237500完成后减半；验证2500、常规保存25000及最终。各模型/倍率从头训练，不更改V1定义，不运行远端训练或编造结果。保留旧pilot的cosine语义；新源码不伪称旧checkpoint可无条件恢复。

## 分工与文件所有权

- 主代理：config.py、experiments.py、CLI、configs、实验清单、说明和计划状态；组织配置生成/依赖记录，整体验证。
- scheduler代理：engine.py、scheduler.py、test_engine.py及新增调度测试；实现MultiStep、成功更新与恢复一致性、验证点保存策略。
- model代理：model.py、variants.py及新增模型接入测试；R2/FFN/Fuse、阶段长度及固定首层排名接入，完整来源/共有初始化；保留implementation下原参考源码。
- 独立审阅：完成实现后按文件交叉只读核验调度、配置身份、依赖和论文边界，主代理负责集成修正。

读取来源建议、V1、26次CSV、现有参考实现与训练/评测接口。配置允许具体模型R0/R1-A/B/C、R2、FFN、Fuse、R1-fixed-ranking；分支载体用model.base_variant=B或C表示，模型增量参数放overrides。R1-S和FFN宽度必须通过记录解析，禁止默填获胜者。

## 验收

26个run有唯一身份、完整固定参数或显式依赖；配置生成拒绝未解析依赖及错误记录；每个实际模型可训练/评测/恢复且身份不混淆。调度节点前后连续与恢复一致、失败不推进、中心每成功更新只提交一次。模型比较公共层初值一致，机制对照与V1定义对应。CSV和计划匹配，CLI与真实小型配对fixture端到端通过，全部产物可追溯。

使用using-research-writing、paper-orchestration、experiment-results-planning、verification，完成规范及独立质量审阅，记录capability-use audit。
