"""
Simple test for RotaryMoE model
简单测试脚本
"""

print("=" * 60)
print("RotaryMoE Model Test")
print("=" * 60)

# Step 1: Import
print("\n[1/5] Importing modules...")
try:
    import torch

    print(f"  ✓ PyTorch {torch.__version__}")
    print(f"  ✓ CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"  ✗ PyTorch not found: {e}")
    exit(1)

# Step 2: Load config
print("\n[2/5] Loading config...")
try:
    from config import RotaryMoEConfig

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
    print(f"  ✓ Config loaded")
    print(f"    Hidden size: {config.hidden_size}")
    print(f"    Layers: {config.num_hidden_layers}")
    print(f"    Experts: {config.num_experts}")
except Exception as e:
    print(f"  ✗ Config error: {e}")
    exit(1)

# Step 3: Create model
print("\n[3/5] Creating model...")
try:
    from model import RotaryMoEForCausalLM

    model = RotaryMoEForCausalLM(config)
    params = model.get_num_parameters()
    print(f"  ✓ Model created")
    print(f"    Parameters: {params:,} ({params / 1e6:.1f}M)")
except Exception as e:
    print(f"  ✗ Model creation error: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Step 4: Test forward pass
print("\n[4/5] Testing forward pass...")
try:
    input_ids = torch.randint(0, 10000, (1, 32))
    with torch.no_grad():
        outputs = model(input_ids)
    print(f"  ✓ Forward pass successful")
    print(f"    Input shape: {input_ids.shape}")
    print(f"    Output shape: {outputs.logits.shape}")
except Exception as e:
    print(f"  ✗ Forward pass error: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Step 5: Test generation
print("\n[5/5] Testing generation...")
try:
    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=10)
    print(f"  ✓ Generation successful")
    print(f"    Input length: {input_ids.shape[1]}")
    print(f"    Output length: {generated.shape[1]}")
except Exception as e:
    print(f"  ✗ Generation error: {e}")
    import traceback

    traceback.print_exc()
    exit(1)

# Summary
print("\n" + "=" * 60)
print("✓ All tests passed!")
print("=" * 60)
print("\nModel is ready for use!")
print("\nTo start interactive chat, run:")
print("  python chat.py")
print("\nTo run benchmarks, run:")
print("  python benchmark.py")
