#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quick test for RotaryMoE"""

print("Starting RotaryMoE test...")

import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Test model creation
from config import RotaryMoEConfig
from model import RotaryMoEForCausalLM

config = RotaryMoEConfig(
    vocab_size=10000,
    hidden_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    head_dim=64,
    intermediate_size=512,
    num_experts=4,
    expert_intermediate_size=128,
    shared_expert_intermediate_size=64,
)

print("Creating model...")
model = RotaryMoEForCausalLM(config)
print(f"Model created! Parameters: {model.get_num_parameters() / 1e6:.1f}M")

# Test forward pass
input_ids = torch.randint(0, 10000, (1, 32))
print("Testing forward pass...")
outputs = model(input_ids)
print(f"Output shape: {outputs.logits.shape}")

# Test generation
print("Testing generation...")
generated = model.generate(input_ids, max_new_tokens=10)
print(f"Generated shape: {generated.shape}")

print("\nAll tests passed!")
print("\nModel is ready for use!")
