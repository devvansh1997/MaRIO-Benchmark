import torch
from transformers import AutoModelForCausalLM

model_id = "AIDC-AI/Ovis2.5-9B"

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto"
)

print("Model loaded successfully.")
print("Model device:", next(model.parameters()).device)
