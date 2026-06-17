# from datasets import load_dataset
# traindata = load_dataset('/workspace/data/qwen_moe_test/wikitext', 'wikitext-2-raw-v1', split='train')
# testdata = load_dataset('/workspace/data/qwen_moe_test/wikitext', 'wikitext-2-raw-v1', split='test')

# print(traindata)

# /workspace/data/model/qwen/Qwen1.5-0.5B
# /workspace/data/model/qwen/Qwen1.5-MoE-A2.7B

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig


# 确认数据源完整性和正确性
# 更新程序版本
# 修改代码逻辑，确保不会产生过大的头部
model_name = "/workspace/data/model/deepseek/deepseek-moe-16b-base-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model.generation_config = GenerationConfig.from_pretrained(model_name)
model.generation_config.pad_token_id = model.generation_config.eos_token_id

print(model)