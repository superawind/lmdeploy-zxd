from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Tuple,  List
import argparse
import torch
import os

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['TORCH_USE_CUDA_DSA'] = '1'

def build_inputs_qwenchat(query: str, history: List[Tuple[str, str]] = None):
    if history is None:
        history=[]
    messages = ""
    system_prompt = "You are a helpful assistant."
    messages = [f'<|im_start|>system\n{system_prompt}<|im_end|>\n']
    for i, (question, answer) in enumerate(history):
        messages.append(f'<|im_start|>user\n{question.strip()}<|im_end|>\n<|im_start|>assistant\n{answer.strip()}<|im_end|>\n')
    messages.append(f'<|im_start|>user\n{query.strip()}<|im_end|>\n<|im_start|>assistant\n')
    return ''.join(messages)

parser = argparse.ArgumentParser(description="GPT-Q Model Test")
parser.add_argument(
    "--model",
    type=str,
    default="/workspace/qwen_moe_4x7",
    # default="/workspace/qwen_moe_awq_int4_v1",
    help="请输入模型路径",
)
args = parser.parse_args()

device = "cuda" # the device to load the model onto

model_path = args.model


model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    trust_remote_code=True,
    use_safetensors = True,  # disable_exllama=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# query = "The capital of France is"
query = "如何学习好数学？"
prompt = query
prompt = build_inputs_qwenchat(query, [])

model_inputs = tokenizer([prompt], return_tensors="pt").to(device)

generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=2048
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)