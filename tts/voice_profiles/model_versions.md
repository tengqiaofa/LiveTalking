# 模型版本清单

每轮训练结束后，按下面模板登记模型版本，保证可复现、可比较、可回滚。

## 建议字段

| 模型版本 | 音色ID | 训练引擎 | 数据版本 | 学习率 | Batch | Epoch/Step | 训练时间 | 输出目录 | 试听结论 | 是否保留 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| m0 | female_default | gpt-sovits | v0 | - | - | - | - | `profiles/female_default/training_output` | 待训练 | 是 |
| m0 | male_default | gpt-sovits | v0 | - | - | - | - | `profiles/male_default/training_output` | 待训练 | 是 |

## 结论模板

- 继续训练：本轮质量提升明确，但仍有可优化空间。
- 停止训练：当前质量已满足上线要求，后续仅在数据版本升级时再训练。
- 回滚旧版：当前版本出现明显退化，如吞字、拖尾、噪声、稳定性下降。
