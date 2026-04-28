# 农业病虫害大模型应用实验

本项目根据《实验5 大模型的农业应用》要求构建，围绕农业病虫害数据集完成：

- 数据清洗：从 Excel 中抽取“病虫害名称-症状描述-防治方案”三联数据
- 数据划分：按 80%/20% 生成训练集与测试集
- 指令微调数据：导出 Alpaca/ChatML 风格 JSONL，可用于 LoRA 指令微调
- 模型训练：提供 Transformers + PEFT 的 LoRA 训练脚本和 LLaMA-Factory 配置示例
- 应用演示：实现“用户输入症状 -> 输出病虫害名称 + 防治建议”的命令行原型
- 性能评估：统计识别准确率、平均响应时间，并生成实验报告草稿

## 目录结构

```text
.
├── 农业病虫害/                 # 原始农业病虫害 Excel 数据集
├── configs/
│   └── llamafactory_lora.yaml  # LLaMA-Factory LoRA 微调配置示例
├── data/processed/             # 清洗后的数据输出目录
├── reports/                    # 评估报告输出目录
├── scripts/
│   ├── prepare_dataset.py      # 清洗、划分、生成指令数据
│   ├── train_lora.py           # Transformers + PEFT LoRA 训练脚本
│   ├── demo.py                 # 命令行应用演示
│   └── evaluate.py             # 测试集评估与报告生成
└── src/agri_llm_app/
    ├── data.py                 # 数据读取与清洗
    ├── prompts.py              # 指令模板
    └── retriever.py            # 离线检索式诊断基线
```

## 环境安装

数据处理和演示最少需要：

```bash
python3 -m pip install -r requirements.txt
```

如果只运行当前项目的数据清洗和检索演示，`pandas`、`openpyxl` 即可。`.xls` 文件需要 `xlrd>=2.0.1`，未安装时脚本会跳过 `.xls` 并在日志中提示。

LoRA 微调需要额外准备 GPU 环境，并安装：

```bash
python3 -m pip install torch transformers datasets peft accelerate
```

## 使用流程

1. 清洗数据并划分训练/测试集：

```bash
python3 scripts/prepare_dataset.py --raw-dir 农业病虫害 --out-dir data/processed
```

2. 运行命令行演示：

```bash
python3 scripts/demo.py --data data/processed/triples.jsonl
```

也可以直接传入症状：

```bash
python3 scripts/demo.py --data data/processed/triples.jsonl --query "水稻叶片出现暗绿色水渍状病斑，逐渐扩大呈纺锤形"
```

3. 评估测试集：

```bash
python3 scripts/evaluate.py --kb data/processed/triples.jsonl --test data/processed/test.jsonl --report reports/evaluation_report.md
```

4. 使用 Transformers + PEFT 进行 LoRA 微调：

```bash
python3 scripts/train_lora.py \
  --model_name_or_path /path/to/base-model \
  --train_file data/processed/instruction_train.jsonl \
  --eval_file data/processed/instruction_test.jsonl \
  --output_dir outputs/agri-lora
```

或者将 `configs/llamafactory_lora.yaml` 中的 `model_name_or_path` 改为本地模型路径后，用 LLaMA-Factory 训练。

## 8 卡 3090 服务器训练

在服务器上拉取仓库后，推荐按下面流程执行：

```bash
git clone <your-repo-url>
cd <repo>

bash scripts/setup_server_env.sh
bash scripts/server_smoke_test.sh

MODEL_PATH=/data/models/Qwen2.5-7B-Instruct bash scripts/run_lora_8x3090.sh
```

其中 `MODEL_PATH` 必须替换为服务器上的本地基础模型目录。8 张 3090 推荐先使用 7B 或 14B 级别模型做 LoRA 微调；如果训练更大模型，建议改用 LLaMA-Factory + DeepSpeed ZeRO 配置。

训练输出会写入：

- `outputs/agri-lora/`：LoRA adapter 和 tokenizer
- `reports/evaluation_report.md`：评估报告
- 训练日志：终端输出中包含 loss、eval loss、训练进度等信息

## 输出文件

`prepare_dataset.py` 会生成：

- `triples.jsonl`：完整三联知识库
- `train.jsonl` / `test.jsonl`：80%/20% 划分后的三联数据
- `instruction_train.jsonl` / `instruction_test.jsonl`：指令微调数据
- `dataset_info.json`：数据规模、字段、跳过文件等元信息
- `llamafactory_dataset_info.json`：LLaMA-Factory 数据集注册片段

`evaluate.py` 会生成 Markdown 报告，包含准确率、响应时间、错误案例和 3 组典型演示结果。
