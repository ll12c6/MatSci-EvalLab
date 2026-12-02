# 来源与贡献说明

## 上游来源

MatSci-EvalLab 是基于 [Jun-Kai-Zhang/MatSciBench](https://github.com/Jun-Kai-Zhang/MatSciBench) 的评测工程与微调实验扩展。

- 起始代码版本：`042be2852ea6005a021d03f6501b0a56349bbda0`。
- 原论文：[MatSciBench: Benchmarking the Reasoning Ability of Large Language Models in Materials Science](https://arxiv.org/abs/2510.12171)。
- 原始数据集：[JunkaiZ/MatSciBench](https://huggingface.co/datasets/JunkaiZ/MatSciBench)。
- 上游作者与 BibTeX 引用保留在 [README](README.md) 中。

仓库保留上游 Git 历史。本地 `upstream` 远程指向原项目，`origin` 指向个人维护的 MatSci-EvalLab 仓库。新仓库的所有权不改变上游代码、基准题集和原有评测方法的作者归属。

本地起始版本未附带 LICENSE 文件，因此本仓库不为第三方代码或数据补充、推定或替换许可证。使用或再次分发上游材料时，应核对对应来源的授权说明。

## 本项目扩展

- 评测工程：确定性抽样、失败记录、运行指纹、分组分析与同题配对统计。
- 生成协议：显式控制并核验实际生成参数，记录模型默认采样设置造成的实验问题与修复。
- 训练流程：单卡 QLoRA、训练前检查、监督掩码检查、适配器保存与重载。
- 自编数据：V1/V2 数据生成与数值审计，训练与开发验证按模板族隔离；与基准做词面近重复筛查。
- 实验与操作：V1/V2 对照、冻结的迁移评测配置、VS Code 任务与中文操作指南。

详见 [项目计划](docs/PROJECT_PLAN_ZH.md)、[实验日志](docs/EXPERIMENT_LOG_ZH.md) 和 [结果摘要](docs/validation/worked_v2_results_summary.json)。40 道合成开发验证题上的结果应按该范围描述，不能写成 MatSciBench 全量成绩。

## 仓库保存范围

Git 保存代码、自编数据、配置、测试与实验摘要。模型、原始下载数据、虚拟环境、缓存及完整运行产物由 `.gitignore` 排除；它们仍保留在本地。

数据审计使用文件的原始字节计算 SHA-256。`.gitattributes` 禁止 Git 自动转换 Python、JSON、JSONL 和 CSV 文件的换行符，使提交及不同系统上的检出保留已审计的原始字节。不要为了格式统一而直接改写已有实验数据或重新生成其指纹。
