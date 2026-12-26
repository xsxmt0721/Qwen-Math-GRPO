import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.config import load_env


model_path = load_env()["BASEMODEL_DIR"]

def load_model():
    print(f"正在从 {model_path} 加载模型...")
    
    # 2. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 3. 加载模型
    # 使用 device_map="auto" 自动分配显存，torch_dtype 建议设为 torch.bfloat16 (如果 GPU 支持)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True
    )
    
    print(f"模型加载成功！device_map: {model.hf_device_map}")
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = load_model()
    # 简单测试一下
    print("模型配置:", model.config)