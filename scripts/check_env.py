"""Offline installation test. Add --gpu for one tiny NF4 + LoRA training step."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
import sys
import tempfile

import torch
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedTokenizerFast,
    Qwen2Config, Qwen2ForCausalLM,
)
from trl import GRPOTrainer, SFTConfig, SFTTrainer

from utils.config import ROOT, load_env


def check_gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU test requires an NVIDIA GPU with CUDA and BF16 support")
    print("GPU:", torch.cuda.get_device_name(0), "CUDA:", torch.version.cuda)
    cache = ROOT / ".runtime"
    cache.mkdir(exist_ok=True)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        model_dir = Path(tmp) / "toy"
        config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0)
        Qwen2ForCausalLM(config).save_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
        model.config.use_cache = False
        vocab = {s: i for i, s in enumerate(["<pad>", "<unk>", "<eos>", "1", "+", "=", "2"])}
        backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                     unk_token="<unk>", eos_token="<eos>")
        trainer = SFTTrainer(
            model=model, processing_class=tok,
            train_dataset=Dataset.from_dict({"text": ["1 + 1 = 2 <eos>"] * 2}),
            peft_config=LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"], r=4),
            args=SFTConfig(output_dir=tmp, max_steps=1, bf16=True, max_seq_length=32,
                           per_device_train_batch_size=1, report_to="none",
                           save_strategy="no", disable_tqdm=True),
        )
        result = trainer.train()
        changed = any(torch.count_nonzero(p).item() for n, p in trainer.model.named_parameters()
                      if "lora_B" in n)
        if not changed or not 0 < result.training_loss < float("inf"):
            raise RuntimeError("No valid LoRA update")
        print("NF4 + LoRA: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    print(platform.platform(), sys.executable)
    for name in ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "bitsandbytes"):
        print(name, version(name))
    print("Trainers:", SFTTrainer.__name__, GRPOTrainer.__name__)
    env = load_env()
    for key in ("DATA_DIR", "DATA_SPLIT_DIR", "BASEMODEL_DIR", "REF_SAVE"):
        print(key, env[key])
    if args.gpu:
        check_gpu()


if __name__ == "__main__":
    main()
