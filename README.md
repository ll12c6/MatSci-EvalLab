# MatSci-EvalLab

材料科学大模型的可复现评测与单卡 QLoRA 实验项目。

本项目基于 [MatSciBench](https://github.com/Jun-Kai-Zhang/MatSciBench) 扩展，重点是让数据、训练、生成参数和评测结论可以追溯与复核。原始题集和基础评测方法归原作者所有；本项目新增的工作见下文及 [来源与贡献说明](UPSTREAM.md)。

## 本项目新增的工作

- 确定性抽样、失败样本保留、数据与模型 SHA-256 指纹、分组指标及同题配对比较。
- 实际生效的生成配置核验、重复输出检查，修复模型默认采样参数覆盖贪心设置的问题。
- 160 条自编训练数据、40 条按模板族隔离的开发验证题，以及 V2 训练答案中的 480 个可重算中间计算步骤。
- 在 8GB 单卡上完成 Qwen3-4B 的 NF4/BF16 QLoRA、适配器保存与重载，以及 V1/V2 解答监督对照。
- VS Code 任务入口：检查、训练、加载、评测和固定 MatSciBench 子集迁移验证。

## 已验证的实验

**60 道独立复核题：基础模型 35.0%，V2 43.3%，观察差值 +8.3 个百分点。**

在新推理前固定 V2、1024-token 输出预算和评分协议，从 MatSciBench 单数值纯文本候选池中排除历史本地评测的 30 道题，选定另 60 道题：

| 指标 | 基础模型 | V2 |
| --- | ---: | ---: |
| 正确数 | 21/60（35.0%） | 26/60（43.3%） |
| 答案提取率 | 66.7% | 76.7% |
| 长度截断数 | 24 | 14 |

V2 新增答对 6 题、回退 1 题，净增 5 题。配对 bootstrap 95% 区间为 **[0, +16.7] 个百分点**，包含零；单训练种子、小样本和类别分布限制了泛化结论。这是固定单数值纯文本子集上、严格 boxed 终答与 1% 相对容差下的观察，不是 MatSciBench 全量或论文可比成绩。

已复核 120 条回答的评分、输入和输出 token、运行与模型指纹，重新生成的统计与报告一致。4 道新增答对题的基础输出被截断，另外两道涉及终答指数遗漏和单位换算。部分判对回答仍存在中间推导错误；终答准确率不等于推理步骤正确率，也不据输出变短宣称推理提速。详见 [独立复核结果与案例](docs/validation/matsci_confirmation_results_summary.json)。

### 合成开发集与诊断过程

以下为 **40 道合成开发验证题**的结果，不是 MatSciBench 全量成绩。生成上限均为 512 tokens，使用相同的答案提取和数值评分协议。

| 指标 | 基础模型 | V1 适配器 | V2 适配器 |
| --- | ---: | ---: | ---: |
| 正确数 | 15/40 | 16/40 | 20/40 |
| 正确率 | 37.5% | 40.0% | 50.0% |
| 最终答案提取率 | 42.5% | 77.5% | 92.5% |
| 长度截断数 | 23 | 9 | 2 |

V2 在相同 160 道训练题上增加中间解答步骤，保持训练超参数不变。相对 V1，正确率提高 **10 个百分点**：8 题由错变对、4 题由对变错；两次评测的 40 条基础模型输出完全一致。提升集中在弹性应变能题族，配对 bootstrap 的 95% 区间为 **[-7.5, +25.0] 个百分点**，暂不能据此声称广泛、稳定的能力提升。V2 的目标答案更长，该对照也不等同于固定监督 token 预算的实验。

实验详情见 [实验日志](docs/EXPERIMENT_LOG_ZH.md) 和 [合成开发集结果](docs/validation/worked_v2_results_summary.json)。

在另行固定的 **20 道 MatSciBench 单数值纯文本题**上完成了迁移与长度诊断：

| 输出上限 | 基础模型 | V2 | 基础/V2 截断 |
| --- | ---: | ---: | ---: |
| 512 tokens | 4/20（20%） | 4/20（20%） | 13 / 11 |
| 1024 tokens | 6/20（30%） | 8/20（40%） | 9 / 5 |

512 → 1024 的全部 40 条输出前缀匹配。同为 1024-token 预算时，V2 新增答对 2 题、无回退；配对 bootstrap 95% 区间为 [0, +25] 个百分点。一个收益案例是终答保留了科学计数法指数，另一个是完成单位换算并给出终答。V2 自身的 20% → 40% 包含长度预算变化，不能全部归因为微调；小样本结果也不能作为全量成绩或稳定泛化提升。

证据见 [512-token 结果](docs/validation/matsci_transfer_results_summary.json) 和 [1024-token 结果及前缀审计](docs/validation/matsci_transfer_budget_results_summary.json)。任务 16 的 60 题独立复核已完成，结果见本节开头；与原 20 题诊断分别报告。第一版已完成数据审计、V1/V2 微调、解码修复、预算诊断和独立复核，评测设计与实验协议见 [项目计划](docs/PROJECT_PLAN_ZH.md)。

## 在 VS Code 中运行

按 [VS Code 操作指南](docs/VSCODE_QUICKSTART_ZH.md) 准备环境并运行任务；数据、显存和微调参数详见 [训练指南](docs/TRAINING_GUIDE_ZH.md)。

仓库包含代码、自编数据、实验配置、测试和结果摘要。模型权重、下载的原始数据、虚拟环境、缓存和完整运行产物保存在本地，不随 Git 上传。首次克隆需按指南准备这些资源；冻结的实验配置引用已有本地运行路径，重现实验时需要生成相应产物或指定自己的运行路径。结果摘要不能替代模型适配器文件。

## 协作与保护

修改流程与主分支保护要求见 [协作说明](CONTRIBUTING.md)；自动化助手遵循 [项目操作规则](AGENTS.md)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `evaluation/` | 评测、运行记录、数据审计与配对比较 |
| `training/` | 数据生成、审计、QLoRA、推理与迁移评测 |
| `data/` | 自编 V1/V2 训练与开发验证数据、审计记录 |
| `scripts/`、`.vscode/` | 环境准备、下载监控与 VS Code 任务 |
| `tests/` | 评测与训练流程的回归检查 |
| `docs/` | 中文指南、实验日志及结果摘要 |
| `methods/`、`utils/` | 上游方法及本项目的提示词、接口扩展 |

## 上游基准背景与使用说明

以下保留基于上游 README 的基准背景、使用方式和引用信息，其中标注了本项目新增的评测功能。来源为 [Jun-Kai-Zhang/MatSciBench](https://github.com/Jun-Kai-Zhang/MatSciBench)，起始版本为 `042be2852ea6005a021d03f6501b0a56349bbda0`。

MatSciBench is a college-level materials science reasoning benchmark for evaluating large language models on quantitative, symbolic, and multimodal question answering.

- Paper: [MatSciBench: Benchmarking the Reasoning Ability of Large Language Models in Materials Science](https://arxiv.org/abs/2510.12171)
- Dataset: [JunkaiZ/MatSciBench on Hugging Face](https://huggingface.co/datasets/JunkaiZ/MatSciBench)

The benchmark contains 1,340 materials science problems with reference solutions, final answers, units, difficulty labels, domain annotations, and embedded image inputs where needed. The public dataset is hosted on Hugging Face; this repository contains the evaluation code and prompting methods.

## Highlights

- Covers core materials science topics across materials, properties, structures, fundamental mechanisms, processes, and failure mechanisms.
- Includes numerical, formula, and multiple-choice answer formats.
- Provides step-by-step reference solutions for judging and error analysis.
- Supports text-only and multimodal model evaluation.
- Includes rule-based judging for numerical answers and optional LLM judging for formula answers.
- Implements multiple reasoning strategies: base prompting, tool augmentation, self-correction, and self-consistency.

## Repository Layout

```text
evaluation/   Evaluation entry point, judges, graders, and model registry
methods/      Prompting and reasoning methods used by the evaluator
utils/        API, dataset loading, image handling, and execution utilities
```

## Installation

Create the conda environment from the provided specification:

```bash
conda env create -f environment.yml
conda activate matsci-bench
```

The evaluator calls OpenAI-compatible chat completion endpoints. Set the API key for the model provider you plan to use:

```bash
export GEMINI_API_KEY=...
export OPENAI_API_KEY=...
export OPENROUTER_API_KEY=...
export DEEPSEEK_API_KEY=...
export QWEN_API_KEY=...
```

Only the key for the selected model is required. Model names, endpoints, and required environment variables are configured in `evaluation/model_registry.py`.

## Dataset

The default evaluation dataset is `JunkaiZ/MatSciBench`, split `test`.

```python
from datasets import load_dataset

dataset = load_dataset("JunkaiZ/MatSciBench", split="test")
print(dataset[0])
```

Important columns include:

- `qid`: question identifier
- `type`: answer type, `NUM` or `FORMULA`
- `question`: problem statement
- `image`: embedded image inputs, or an empty list
- `solution`: reference solution
- `answer`: final reference answer
- `unit`: expected unit
- `number_of_answers`: `single` or `multiple`
- `difficulty_level`: difficulty label
- `primary_category` and topic columns: domain annotations
- `source` and `original_qid`: source metadata

## Running Evaluation

Run the full benchmark with optional LLM judging for formula answers:

```bash
python evaluation/eval.py \
  --model gemini-2.5-flash \
  --method base \
  --llm_judge \
  --num_workers 8 \
  --output_dir results/evaluation
```

Supported methods:

- `base`: direct chain-of-thought prompting
- `verified`: single-pass materials-science prompt with sign, magnitude, units, and answer-order checks (this extension)
- `answer_first`: short answer-first prompt retained as an ablation; its 10-question trial lost accuracy
- `tool`: prompts the model to write Python code, executes it, and asks for a final answer
- `correction`: self-correction after an initial answer
- `consistency`: self-consistency prompting with higher sampling temperature

The evaluator writes timestamped CSV files containing model outputs, extracted final answers, reference answers, judge decisions, judge reasoning, token counts, and image metadata.

### Reproducible local evaluation extension

For a portable evaluator environment on Windows, use Python 3.12 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-eval.txt
```

Start a local OpenAI-compatible model server separately. Then run a seeded sample against its `/v1` endpoint (replace the model name and dataset commit SHA):

For this Windows machine's RTX 5060 Laptop GPU, `scripts/setup_local_model.ps1` downloads a pinned [llama.cpp CUDA build](https://github.com/ggml-org/llama.cpp/releases/tag/b12602) and the Apache 2.0 [Qwen3-4B-Instruct-2507 Q4_K_M model](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) into ignored project folders. It verifies all three SHA-256 hashes and downloads about 3.2 GB. Start it with:

```powershell
pwsh -NoProfile -File scripts/setup_local_model.ps1
& .\vendor\llama-b12602\bin\llama-server.exe `
  -m .\models\qwen3-4b-instruct-2507\Qwen3-4B-Instruct-2507-Q4_K_M.gguf `
  --alias qwen3-4b-q4km --host 127.0.0.1 --port 8000 `
  --ctx-size 8192 --n-gpu-layers all --parallel 1
```

Keep the server running in that terminal while evaluating from another terminal. Record its `--version` output and actual GPU memory usage with the run artifacts.

```powershell
.\.venv\Scripts\python -m evaluation.eval `
  --model local-baseline --served_model YOUR_SERVED_MODEL `
  --endpoint_url http://127.0.0.1:8000/v1 `
  --model_file models\qwen3-4b-instruct-2507\Qwen3-4B-Instruct-2507-Q4_K_M.gguf `
  --dataset_revision YOUR_DATASET_COMMIT_SHA `
  --method base --sample_size 100 --seed 42 --max_tokens 1024 `
  --num_workers 1 --judge_workers 2
```

For an endpoint that needs a key, set the environment variable and pass `--api_key_env NAME`. For an image-capable local model, add `--multimodal`. The evaluator does not require a key for a local endpoint. `--llm_judge` still requires the configured formula judge provider's key; omit it for fully local, rule-based evaluation.

If the pinned Parquet file is already in `datasets/MatSciBench/MatSciBench.parquet`, replace `--dataset_revision ...` with `--dataset datasets/MatSciBench/MatSciBench.parquet`. The manifest then records the exact file SHA-256. Do not pass `--dataset_revision` for a local file.

Each run writes a CSV and a matching JSON manifest in `results/evaluation/`. The manifest records the dataset selection fingerprint, evaluator code hash, actual decoding settings, package versions, failure counts, and overall and grouped accuracy. Model failures remain in the CSV and accuracy denominator. `--sample_size` selects questions by a stable hash of `--seed` and `qid`, so the same sample can be reused across methods.

Audit a dataset before benchmarking:

```powershell
.\.venv\Scripts\python -m evaluation.audit_dataset `
  --dataset_revision YOUR_DATASET_COMMIT_SHA
```

The audit reports duplicate IDs, missing references, image coverage and answer-type counts. The run manifest reports both accuracy on all attempted questions and accuracy on questions with a reference answer.

Run a second experiment on the same sample, then compare the two JSON manifests:

```powershell
.\.venv\Scripts\python -m evaluation.eval `
  --model local-candidate --served_model YOUR_SERVED_MODEL `
  --endpoint_url http://127.0.0.1:8000/v1 `
  --model_file models\qwen3-4b-instruct-2507\Qwen3-4B-Instruct-2507-Q4_K_M.gguf `
  --dataset_revision YOUR_DATASET_COMMIT_SHA `
  --method verified --temperature 0 `
  --sample_size 100 --seed 42 --max_tokens 1024 `
  --num_workers 1 --judge_workers 2

.\.venv\Scripts\python -m evaluation.compare_runs `
  results\evaluation\BASELINE.json results\evaluation\CANDIDATE.json
```

The comparison refuses mismatched datasets or question sets and reports paired accuracy change with a seeded bootstrap 95% interval. Results are evidence for the exact selected questions and model settings, not a claim about every materials-science problem.

The `verified` method is an experimental prompt variant. It does not use reference answers in the prompt. Compare it with `base` using the same model, dataset, seed, token limit, and temperature before claiming any improvement. The existing `consistency` method also supports `--consistency_samples` and a custom temperature for a separate, higher-cost comparison.

See [the experiment log](docs/EXPERIMENT_LOG_ZH.md) for local GPU comparisons, including the negative prompt experiments and the later QLoRA completion-supervision ablation.

## Synthetic training pilot

The self-authored 200-example pilot (160 train / 40 validation) and its audit report are in [data/synthetic_v1](data/synthetic_v1/README.md). Entire mathematical template families are held out for validation. The generator does not consume benchmark questions; the auditor screens against them for lexical overlap.

[The training guide](docs/TRAINING_GUIDE_ZH.md) documents QLoRA setup, offline checks, actual loss-mask validation, adapter loading, and CPU/CUDA tiny-model smoke evidence. Both 4B QLoRA runs have completed on an 8 GiB laptop GPU. On the same 40-question synthetic development set, V1 scored 16/40 and the worked-solution V2 scored 20/40; truncations fell from 9 to 2. All eight gains were in elastic-energy questions and four other questions regressed. The paired accuracy-difference interval includes zero, so this is not evidence of a stable broad-domain gain or a MatSciBench score. V2 had longer supervision targets, not a matched-token training budget.

The frozen 20-question MatSciBench text-only scalar transfer pilot is ready for VS Code task 14 and has not yet been run. Its strict 1% boxed-scalar scoring differs from the upstream full-benchmark grader. Follow the [VS Code guide](docs/VSCODE_QUICKSTART_ZH.md).

## Model Registry

Add or edit model configurations in `evaluation/model_registry.py`.

Each model entry defines:

- the model name sent to the API
- the OpenAI-compatible endpoint URL
- the environment variable containing its API key
- whether the model supports multimodal inputs

For text-only models, the evaluator automatically skips questions with images. The `tool` and `correction` methods are currently restricted to text-only questions.

## Judging

The evaluation pipeline always applies rule-based judging where possible. Numerical answers are normalized and compared with symbolic and numeric tolerance logic. When `--llm_judge` is enabled, formula questions are additionally judged by the configured formula judge model in `evaluation/model_registry.py`.

The final CSV includes separate rule and LLM judge fields when both are available.

## Citation

If you use MatSciBench, please cite:

```bibtex
@misc{zhang2025matscibenchbenchmarkingreasoningability,
      title={MatSciBench: Benchmarking the Reasoning Ability of Large Language Models in Materials Science},
      author={Junkai Zhang and Jingru Gan and Xiaoxuan Wang and Zian Jia and Changquan Gu and Jianpeng Chen and Yanqiao Zhu and Mingyu Derek Ma and Dawei Zhou and Ling Li and Wei Wang},
      year={2025},
      eprint={2510.12171},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2510.12171},
}
```
