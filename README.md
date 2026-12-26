# 改良 GRPO 算法微调模型：数学推理任务

## 先运行 SFT 参考实验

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
