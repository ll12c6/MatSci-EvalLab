# 第一批训练数据与单卡 QLoRA

本阶段已完成 200 条程序生成样例（160 训练、40 验证）、数值与数据重合审计、训练入口和适配器加载入口。样例由本项目自行编写的模板生成，未读取 MatSciBench 作为生成材料。MatSciBench 仅在审计阶段用于题目文本重合筛查。

这批数据用于验证数据—训练—保存—加载流程，覆盖范围窄，尚不足以声称提升了材料科学解题能力。

## 已验证的内容

2026-11-27，在本机完成：

- 12 项回归测试通过，包含原评测 API 冒烟测试及 7 项新增数据测试。
- 200 条题目的格式、数值反算、单位及模板分组检查通过。
- 与固定版本 MatSciBench 的 1,340 题比较，未检出达到阈值的文本重合候选。
- CPU 微型随机 Qwen3：真实训练 2 步，检查答案损失掩码，保存并重新加载 LoRA；相同精度下 logits 最大差值为 0。
- RTX 5060 Laptop GPU：NF4/BF16 微型 QLoRA 真实训练 2 步，保存并重新加载；相同精度下 logits 最大差值为 0。
- 测试检查了 6 条实际训练器准备的数据，共 350 个监督 token、534 个屏蔽 token。该计数来自测试用分词器，不代表官方 Qwen 分词器。
- 本机 PyTorch 2.15.0+cu132，bitsandbytes 0.50.2。旧版 bitsandbytes 0.48.2 缺少 CUDA 13.2 DLL，已经在独立环境中更换。
- 证据：data/synthetic_v1/audit.json，以及 docs/validation/ 下的 CPU/GPU 冒烟报告。

更新（2026-12-01）：V1/V2 官方 4B 一轮 QLoRA 均已完成。V2 使用同样 160 道训练题的中间计算步骤解答；40 道合成开发题上 V1 16/40、V2 20/40，提取率 77.5% → 92.5%，截断 9 → 2。V2 训练耗时 122.67 s，PyTorch 峰值分配约 4.95 GiB，适配器重载评测及指纹核验通过。观察到的 +10 个百分点集中在弹性能，另有 4 题回退，尚不能认定领域整体稳定提升。下一步运行 VS Code 任务 14，在已冻结的 20 道 MatSciBench 新题上做迁移试验。详见 [实验日志](EXPERIMENT_LOG_ZH.md)。

## 目录

- training/data.py：固定种子、按模板独立随机流的生成器。
- training/audit.py：逆向物理公式校验、单位/文字一致性、数据指纹与重复筛查。
- training/train.py：单卡 QLoRA、离线预检、长度检查、真实损失掩码检查、运行清单及适配器保存。
- training/backend.py：在下载模型之前实际执行 NF4 CUDA 前向和反向运算。
- training/infer.py：按训练清单中的模型 commit 加载适配器；支持同精度基础模型对照。
- training/smoke.py：不下载权重，用微型随机 Qwen3 检查训练和保存加载。
- training/configs/qwen3_4b_qlora.json：第一轮训练配置。
- data/synthetic_v1/：可直接查看的训练样例、验证样例和审计报告。

## 本地立即可执行

以下 PowerShell 命令在项目根目录运行。评测环境保持为 .venv；训练依赖安装在 .venv-train。本机 .venv-train 复用了宿主已有 PyTorch，未修改宿主依赖。迁移到云端应重新创建环境。

离线预检，不下载模型、不训练：

~~~powershell
.\.venv\Scripts\python.exe -B -m training.train --dry-run
~~~

检查 GPU 量化内核：

~~~powershell
.\.venv-train\Scripts\python.exe -B -m training.backend
~~~

重复微型模型训练测试时使用新的报告文件名：

~~~powershell
.\.venv-train\Scripts\python.exe -B -m training.smoke --cuda-4bit --output results/training_smoke_cuda_repeat.json
~~~

重新生成数据时使用新的空目录，旧实验产物不会被覆盖：

~~~powershell
.\.venv\Scripts\python.exe -B -m training.data --output data/synthetic_v1_repeat --seed 42
.\.venv\Scripts\python.exe -B -m training.audit --data-dir data/synthetic_v1_repeat --benchmark-parquet datasets/MatSciBench/MatSciBench.parquet
.\.venv\Scripts\python.exe -B -m training.train --data-dir data/synthetic_v1_repeat --dry-run
~~~

训练/验证文件内容具有确定性。generation.json 另记生成器代码哈希；audit.json 记录基准文件哈希和审计代码哈希。修改数据或校验代码后，旧的审计报告不能直接用于训练。

## 正式训练入口

云端建议先使用单张 24GB NVIDIA GPU，Linux + Python 3.11/3.12。按平台 CUDA 镜像安装匹配的 PyTorch，再安装 requirements-train.txt；依赖文件固定了实际验证的训练 API 版本，PyTorch 则取决于硬件环境。参考 [PyTorch 安装入口](https://pytorch.org/get-started/locally/) 和 [bitsandbytes 安装说明](https://huggingface.co/docs/bitsandbytes/installation)。

默认配置：Qwen/Qwen3-4B-Instruct-2507，NF4 + double quantization，BF16，LoRA rank 16 / alpha 32 / dropout 0.05，all-linear，序列上限 2048，batch 1，梯度累积 16，学习率 1e-4，1 epoch。

先训练两步，确认官方模型能容纳在显存中：

~~~powershell
.\.venv-train\Scripts\python.exe -B -m training.train --max-steps 2 --output results/training/qwen3_4b_smoke
~~~

正式一轮训练用另一个输出目录：

~~~powershell
.\.venv-train\Scripts\python.exe -B -m training.train --output results/training/qwen3_4b_v1
~~~

Linux 中把解释器路径替换成所建环境的 python 即可。运行会下载官方 Safetensors 模型，已有 GGUF 文件不能替代它。首次下载需要网络和足够磁盘。2026-12-01 已通过 VS Code 任务完成两步试训和完整一轮。

脚本先检查数据，再检查 CUDA 内核，随后把模型分支解析为具体 commit；分词器与权重均固定到该 commit。run.json 记录数据/代码哈希、依赖版本、GPU、参数和运行状态。要重现同一次实验，把配置中的 model_revision 改为之前 run.json 的 resolved_model_revision。

长度检查不允许静默截掉答案。训练前还遍历 TRL 准备后的数据，确认提示词和 padding 的标签为 -100，监督只落在 completion。微型测试分词器的长度不能替代正式模型的长度检查。

保存后验证加载：

~~~powershell
.\.venv-train\Scripts\python.exe -B -m training.infer --run results/training/qwen3_4b_v1 --prompt "Convert 2 MPa to Pa." --output results/training/adapter_probe.json
.\.venv-train\Scripts\python.exe -B -m training.infer --run results/training/qwen3_4b_v1 --base-only --prompt "Convert 2 MPa to Pa." --output results/training/base_probe.json
~~~

infer 命令验证适配器文件哈希，使用记录的模型 commit 和同样的 NF4 精度。它是单题加载/生成检查，不是原有评测器的 API 服务，也不会自动生成 MatSciBench 成绩。正式全量对比前还需接入统一推理服务或批量评测适配器。

## 数据设计与解释边界

每个训练模板 20 条，每个验证模板 10 条；模板族固定分组，种子只改变参数。四个主题在两侧均有覆盖，但验证模板不参与训练：

| 主题 | 训练模板 | 验证模板 |
| --- | --- | --- |
| 晶体 | 晶胞密度、Bragg 晶面间距 | 平衡空位分数 |
| 扩散 | Arrhenius 扩散系数、Fick 稳态通量 | 一维扩散均方根位移 |
| 力学 | 轴向伸长、工程剪应变 | 弹性应变能密度 |
| 单位 | 压力、长度 | 扩散系数的面积单位换算 |

同一个单位换算族的正向和反向样例留在同一侧。晶体/材料参数描述为假设材料，不把随机参数归属于某个真实元素。题干明确温度单位、角度定义、线弹性、小应变及一维扩散等条件。

数值检查通过逆关系进行，例如由密度反算每晶胞摩尔质量、由扩散系数反算活化能、由伸长反算应力。单元测试另含手算边界例，覆盖 mm/m、MPa/GPa、平方长度单位等常见错误。它们不能替代材料领域专家对题目和假设的审阅。

近重复筛查使用 NFKC、小写、数字遮盖后的词三元组 Jaccard，阈值 0.5；精确重复另行检查。它能提示文本近似，不能排除语义近似、概念相同或模型预训练污染。存在候选时脚本拒绝训练，不提供一键跳过开关。

公式参考用于核对基础关系，没有复制参考资料中的题目：
- [MIT 材料动力学：Fick 与 Arrhenius 关系](https://ocw.mit.edu/courses/3-21-kinetic-processes-in-materials-spring-2006/2558a1b5bd136913559d72f5d3441919_ls3.pdf)
- [TRL SFT 0.26.0：prompt/completion 与 completion-only loss](https://huggingface.co/docs/trl/v0.26.0/en/sft_trainer)
- [PEFT：4-bit 量化与 LoRA](https://huggingface.co/docs/peft/developer_guides/quantization)

## 下一阶段的验收

先人工抽查每个模板若干样例，再进行官方模型两步训练和加载。以独立验证集选择训练参数；训练损失下降不能作为准确率提升证据。基于验证集决定是否扩展训练样例，再做同精度、同提示、同生成预算的基础模型/微调模型配对评测。

此前看过的 MatSciBench 10 题应标为开发阶段已查看样本。基准题及其答案、改写版本不得进入训练；测试结果不用于反复挑选超参数。保持上游来源说明，公开派生项目之前仍需确认上游源码和数据的许可。

完整训练后，用 VS Code 任务 08 加载新模型，再用任务 09 运行 40 题配对生成评测。详见 [VS Code 指南](VSCODE_QUICKSTART_ZH.md)。
