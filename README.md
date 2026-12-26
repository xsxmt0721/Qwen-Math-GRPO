# 改良 GRPO 算法微调模型：数学推理任务

## Windows 原生 Conda

在 Windows x64 上使用 Anaconda PowerShell Prompt 或已初始化 Conda 的 PowerShell，进入仓库根目录。该配置面向 Qwen2.5-1.5B-Instruct，采用 Python 3.12、[PyTorch 2.9.0 CUDA 12.9](https://pytorch.org/get-started/previous-versions/)、[bitsandbytes 0.48.2](https://huggingface.co/docs/bitsandbytes/v0.48.2/en/installation)、Transformers 4.49.0 和 TRL 0.15.2。不需要 Docker、WSL、单独安装 CUDA Toolkit 或 vLLM。保留原有的 `requirements.txt` 给 Docker 使用。

### 创建环境与检查

```powershell
conda env create -f environment-windows.yml
conda activate qwen-math-win
python -m pip check
python -m scripts.check_env
python -m unittest discover -s tests -v
python -m scripts.quick_eval_ref
```

已创建环境时，从 `conda activate` 开始。首次安装需要从 PyTorch 官方站点下载约 3 GB 的 Windows GPU 安装包。若 PowerShell 无法激活，先打开 Miniconda Prompt 执行 `conda init powershell` 后重开终端，或直接使用 `conda run -n qwen-math-win python -m scripts.check_env`。

没有 NVIDIA GPU 时，可做上述导入、测试、历史预测复核及数据预处理。训练需要支持 BF16 的 NVIDIA GPU 和兼容 CUDA 12.9 的驱动。在下载模型前运行以下检查。

```powershell
nvidia-smi
python -m scripts.check_env --gpu
```

看到 `NF4 + LoRA: OK` 表示随机初始化的小型 Qwen2 模型完成了一步 4-bit 训练并更新了 LoRA 参数。此检查无需模型下载，不能据此推断完整模型所需的显存。

### 准备数据与模型

```powershell
$env:HF_HOME = Join-Path $PWD ".runtime\cache\hf"
python DataLoader/GMS8K.py --save-dir .runtime/data/GSM8K
python DataLoader/MATH.py --save-dir .runtime/data/MATH
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir .runtime/models/qwen2.5-1.5b-prm
```

已存在的 `processed/train.json` 和 `processed/test.json` 可以复用，跳过对应的导入命令。`--force` 会清空目标目录。默认使用已提交的题目划分，训练、验证、测试分别为 2,054、414、1,865 题。

### 运行 SFT

```powershell
python -m ref.train --batch-size 1 --grad-accum-steps 8 --max-length 1024
python -m ref.eval --split SFT_VAL --batch-size 1
```

训练和评测都可单独减小批量。显存不足时可以先试 `--max-length 512`，注意序列打包长度改变后需记录配置。4 GB 显存设备优先运行小模型检查，完整模型训练可能仍然超出显存。确定模型后用 `python -m ref.eval --split TEST --batch-size 1` 做最终测试。重跑同名评测时通过 `--output-dir .runtime/logs/ref_eval/run2` 指定新目录。

### Windows 路径

`utils/config.py` 在 Windows 自动转换容器目录，路径相对于仓库根目录解析。无需改动 Docker 共用的 `.env`。

| 用途 | Windows 默认目录 |
|---|---|
| 数据、原始权重与训练检查点 | `.runtime/data`、`.runtime/models` |
| 划分索引 | `logs/data_split` |
| 新的训练、评测日志 | `.runtime/logs` |

若要复用其他盘的文件，可在仓库根目录新建 UTF-8 的 `.env.windows`，只写需覆盖的键。该文件不会提交，也不会在 Linux 容器内生效。例如：

```dotenv
DATA_DIR=D:/MathRL/Data
BASEMODEL_DIR=D:/MathRL/Models/qwen2.5-1.5b-prm
PRM_DIR=D:/MathRL/Models/qwen2.5-1.5b-prm
REF_SAVE=D:/MathRL/Models/sft-run-01
```

需要重划时先在 `.env.windows` 中设置 `DATA_SPLIT_DIR=.runtime/split`，再执行 `python -m scripts.data_split --data GSM8K MATH`，以保留仓库的历史索引。可用 `python -m scripts.check_env` 查看实际路径。切回 Docker 时请按下方 Linux 步骤操作。

## Linux 或 WSL2 下使用 Docker

以下命令在 Linux 或 WSL2 的 Bash 中执行，需安装 Docker、支持 `gpus: all` 的 Compose 和 NVIDIA GPU 容器运行环境。仓库使用 Qwen2.5-1.5B-Instruct，`.env` 的 `BASEMODEL_DIR` 和 `PRM_DIR` 共用同一份原始权重。默认镜像里的 Transformers 4.46.3 不支持 Qwen3.5。

```bash
mkdir -p ~/MathRL/Data ~/MathRL/Models
git clone https://github.com/xsxmt0721/Qwen-Math-GRPO.git ~/MathRL/Core
cd ~/MathRL/Core
docker compose build
docker compose up -d
docker compose exec mathrl nvidia-smi
docker compose exec mathrl bash
```

以下命令在容器的 `/workspace` 目录执行。若仓库在其他路径，请先将 Compose 中挂载到 `/workspace` 的宿主机路径改为实际目录。

```bash
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir /models/qwen2.5-1.5b-prm
python DataLoader/GMS8K.py --save-dir /data/GSM8K
python DataLoader/MATH.py --save-dir /data/MATH
python -m scripts.quick_eval_ref
python -m unittest discover -s tests -v
python -m ref.train
python -m ref.eval --split SFT_VAL
```

- 数据导入脚本的文件名是 `GMS8K.py`。目录非空时可复用已处理的数据。旧 GSM8K 文件使用 `\box{}`，要切换为 `\boxed{}` 请先备份旧目录，再导入到空目录。`--force` 会清空对应目录。
- 复核历史结果时保留仓库的 `logs/data_split`。GSM8K 使用 main，MATH 使用 default（Precalculus）。验证集共 414 题，分项结果见 [报告](Report.md#sft-参考基线模型)。`scripts.quick_eval_ref` 直接读取已提交的预测文件，无需下载权重或训练。
- 重划数据前将 `.env` 的 `DATA_SPLIT_DIR` 设为新的目录，例如 `/workspace/.runtime/split`，再运行 `python scripts/data_split.py --data GSM8K MATH`。脚本自动保留原始 test.json。`--keep-test` 仅用于数据文件与顺序均未变化的已有划分。
- `ref.eval` 和后续 `train` 默认按步数选择 `REF_SAVE` 下最新的 LoRA 检查点。可在 `.env` 中添加 `REF_CHECKPOINT=checkpoint-138` 指定已有检查点，也可以通过 `ref.eval --checkpoint` 单独指定评测权重。每次新训练建议设置独立的 `REF_SAVE`，避免混用不同实验的检查点。
- 新评测结果写入 `.runtime/logs/ref_eval/<检查点>/<划分>/`，目录已存在时请用 `--output-dir` 指定新目录。每题贪心生成一次，只从新增文本中提取最后一个答案框（兼容旧 `\box`）。末框损坏、缺失或为空均判错。按去除首尾空白后的字符串精确匹配，不判断数学等价性。确定模型和评测规则后运行 `python -m ref.eval --split TEST`。
- 若要查看长度分布，可运行 `python -m scripts.get_length_distribution`。

## 可选数据与后续训练

```bash
python DataLoader/CMATH.py --save-dir /data/CMATH
python DataLoader/DEEPMATH-103K.py --save-dir /data/DEEPMATH-103K
```

如需将其他数据加入训练，先使用独立的划分目录，再用 `scripts/data_split.py --data` 明确列出目标数据集。SFT 加载器会合并该目录元数据中列出的数据集。

## 训练奖励模型并评估
```
python -m reward.train
python -m reward.eval
```
## 启动 GRPO 训练
```
python -m train
```

## 测试
```
python -m test
```

## 展示真实输出
```
python -m presentation
```
