import argparse
import os

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from utils.config import load_env, log_dir as project_log_dir
from utils.dataloader import DataLoader


os.environ["WANDB_MODE"] = "offline"

env = load_env()

DATA_DIR: str = env.get("DATA_DIR", "/data")
SPLIT_DIR: str = env.get("DATA_SPLIT_DIR", "/data_split")

MODEL_PATH: str = env.get("BASEMODEL_DIR", "")
SAVE_PATH: str = env.get("REF_SAVE", "")

class train_config:
    log_dir = project_log_dir("ref_train", runtime=True)
    
    cuda_use: bool = True
    batch_size: int = 2
    eval_batch_size: int = 1
    epochs: int = 3
    learning_rate = 2e-4
    weight_decay = 0.0
    max_grad_norm = 1.0
    grad_accum_steps = 4
    max_length = 1024

    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.05

    log_step = 5

    seed = 42
    shuffle: bool = True
    transform: bool = True
    transform_all_ans: bool = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=train_config.batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=train_config.grad_accum_steps)
    parser.add_argument("--max-length", type=int, default=train_config.max_length)
    args = parser.parse_args()
    if min(args.batch_size, args.grad_accum_steps, args.max_length) < 1:
        parser.error("Batch size, gradient accumulation and sequence length must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Reference SFT requires a CUDA GPU with BF16 support")

    # 导入数据
    train_loader = DataLoader(
        data_dir=DATA_DIR,
        split_dir=SPLIT_DIR,
        data_type="SFT_TRAIN",
        batch_size=args.batch_size,
        shuffle=train_config.shuffle,
        transform=train_config.transform,
        transform_all_ans=train_config.transform_all_ans,
        seed=train_config.seed,
    )
    val_loader = DataLoader(
        data_dir=DATA_DIR,
        split_dir=SPLIT_DIR,
        data_type="SFT_VAL",
        batch_size=train_config.eval_batch_size,
        shuffle=train_config.shuffle,
        transform=train_config.transform,
        transform_all_ans=train_config.transform_all_ans,
        seed=train_config.seed,
    )
    
    train_dataset = Dataset.from_list(train_loader.data)
    val_dataset = Dataset.from_list(val_loader.data)

    # 加载模型
    compute_dtype = torch.bfloat16 # A5000 支持 BF16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=train_config.lora_r,
        lora_alpha=train_config.lora_alpha,
        lora_dropout=train_config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    training_args = SFTConfig(
        output_dir=SAVE_PATH,
        logging_dir=train_config.log_dir,
        report_to="tensorboard",
        logging_strategy="steps",
        logging_steps=train_config.log_step,
        learning_rate=train_config.learning_rate,
        num_train_epochs=train_config.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        per_device_eval_batch_size=train_config.eval_batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=True,
        gradient_checkpointing=True,
        max_seq_length=args.max_length,
        packing=True,
        dataset_kwargs={"add_special_tokens": False},
    )

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
        args=training_args,
    )

    trainer.train()
