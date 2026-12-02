# V2：中间计算步骤监督对照

本数据集是本项目自编 `synthetic_v1` 的训练解答改写实验。保留相同 160 道训练题、顺序、参数、题号、最终参考答案和 40 道验证题，仅替换训练 completion，并记录 `calculation_steps` 便于核查。验证 JSONL 与 V1 逐字节相同，沿用原版本和题号。

每条训练解答明确列出单位换算、公式代入、中间数值和最终 boxed 数值。共 480 个计算步骤，显示 10 位有效数字、中间计算使用未舍入值、终答 8 位有效数字。无量纲值不追加单位文字。最终值由 V1 的独立逆向物理等式审计核验；所有展示表达式另经白名单 AST 重算测试；8 类题均有已知数值测试。

生成器与审计入口为 `training/worked_data.py`。原 `training/data.py` 和 `training/audit.py` 保持原实现；V2 审计还强制核对所有 160 条训练问题及 40 条验证记录与 V1 一致。与固定 MatSciBench 1,340 题进行数字遮罩词三元组 Jaccard 筛查，阈值 0.5，无重合候选；词面筛查不保证无语义或预训练污染。

独立训练从相同 Qwen3-4B commit 开始；NF4/BF16、1 epoch、rank 16、alpha 32、dropout 0.05、学习率 1e-4、梯度累积 16、seed 42 均与 V1 一致。使用 `training/configs/qwen3_4b_worked_v2.json`，基线和实验规则固定在 `worked_v2_experiment.json`。不继续训练已有 V1 适配器。

这是“标准解答内容”这一项的对照，不扩大问题和公式覆盖；没有新增开方题。解答更长会增加监督 token 暴露和训练成本，不能称为等 token 成本实验。40 题已用于开发诊断，不能作为独立最终测试，不能把它们或改写后的变体加入训练。

VS Code：任务 12 训练，成功后任务 13 评测。新模型和报告使用独立目录。现有验证完成于 CPU 数据和分词检查，V2 真实 GPU 训练与效果仍待实测。初始数据准备记录见 [worked_v2_preparation.json](../../docs/validation/worked_v2_preparation.json)。

进展更新（2026-12-01）：V2 已完成真实一轮训练与 40 题评测，V1 16/40、V2 20/40；详见 [V2 结果摘要](../../docs/validation/worked_v2_results_summary.json)。初始准备文件中的 not_run 属于训练前快照。
