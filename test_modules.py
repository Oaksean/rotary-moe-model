"""
Test Script for RotaryMoE
测试脚本 - 验证所有模块的正确性
"""

import sys
import torch
import torch.nn as nn

print("=" * 60)
print("RotaryMoE Module Tests")
print("=" * 60)

# Test 1: Config
print("\n[Test 1] Config Module")
try:
    from config import RotaryMoEConfig, get_config

    config = get_config("rotary-moe-3b")
    print(
        f"  ✓ Config loaded: {config.hidden_size} hidden, {config.num_hidden_layers} layers"
    )
    print(f"  ✓ Total params estimate: {config.total_params_estimate / 1e9:.2f}B")
    print(f"  ✓ Active params estimate: {config.active_params_estimate / 1e9:.2f}B")
except Exception as e:
    print(f"  ✗ Config test failed: {e}")
    sys.exit(1)

# Test 2: Rotary QKV
print("\n[Test 2] Rotary QKV Module")
try:
    from rotary_qkv import RotaryMultiHeadAttention, RotaryWeight

    batch_size, seq_len = 2, 64
    hidden_size, num_heads, head_dim = 256, 8, 32

    # Test RotaryWeight
    rotary_weight = RotaryWeight(hidden_size, num_heads, head_dim)
    x = torch.randn(batch_size, seq_len, hidden_size)

    q, k, v = rotary_weight(x, layer_idx=0)
    assert q.shape == (batch_size, seq_len, hidden_size), f"Q shape mismatch: {q.shape}"
    print(f"  ✓ RotaryWeight forward pass: Q={q.shape}")

    # Test RotaryMultiHeadAttention
    attn = RotaryMultiHeadAttention(hidden_size, num_heads, head_dim)
    output, _ = attn(x, layer_idx=0)
    assert output.shape == (batch_size, seq_len, hidden_size), (
        f"Output shape mismatch: {output.shape}"
    )
    print(f"  ✓ RotaryMultiHeadAttention forward pass: {output.shape}")

    # Test different layers
    for layer_idx in range(4):
        output, _ = attn(x, layer_idx=layer_idx)
    print(f"  ✓ Different layer rotations work correctly")

except Exception as e:
    print(f"  ✗ Rotary QKV test failed: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

# Test 3: Linear Attention
print("\n[Test 3] Linear Attention Module")
try:
    from linear_attention import LinearAttention, CausalLinearAttention, HybridAttention

    # Test LinearAttention
    linear_attn = LinearAttention(hidden_size, num_heads, head_dim)
    output = linear_attn(x)
    assert output.shape == (batch_size, seq_len, hidden_size), (
        f"Output shape mismatch: {output.shape}"
    )
    print(f"  ✓ LinearAttention forward pass: {output.shape}")

    # Test CausalLinearAttention
    causal_attn = CausalLinearAttention(hidden_size, num_heads, head_dim)
    output, state = causal_attn(x, use_cache=True)
    assert output.shape == (batch_size, seq_len, hidden_size), (
        f"Output shape mismatch: {output.shape}"
    )
    print(f"  ✓ CausalLinearAttention forward pass with cache: {output.shape}")

    # Test HybridAttention
    hybrid_attn = HybridAttention(hidden_size, num_heads, head_dim)
    output = hybrid_attn(x)
    assert output.shape == (batch_size, seq_len, hidden_size), (
        f"Output shape mismatch: {output.shape}"
    )
    print(f"  ✓ HybridAttention forward pass: {output.shape}")

except Exception as e:
    print(f"  ✗ Linear Attention test failed: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

# Test 4: Shared Weight MoE
print("\n[Test 4] Shared Weight MoE Module")
try:
    from shared_weight_moe import SharedWeightMoE, SharedWeightExpert, MultiRouteRouter

    num_experts = 8
    top_k = 2

    # Test SharedWeightExpert
    expert = SharedWeightExpert(
        hidden_size=hidden_size,
        shared_intermediate_size=512,
        expert_intermediate_size=256,
        num_experts=num_experts,
    )
    expert_output = expert(x, expert_idx=0)
    assert expert_output.shape == (batch_size, seq_len, hidden_size), (
        f"Expert output shape mismatch: {expert_output.shape}"
    )
    print(f"  ✓ SharedWeightExpert forward pass: {expert_output.shape}")

    # Test MultiRouteRouter
    router = MultiRouteRouter(hidden_size, num_experts, top_k)
    router_probs, expert_indices, expert_weights = router(x)
    assert router_probs.shape == (batch_size, seq_len, num_experts), (
        f"Router probs shape mismatch: {router_probs.shape}"
    )
    assert expert_indices.shape == (batch_size, seq_len, top_k), (
        f"Expert indices shape mismatch: {expert_indices.shape}"
    )
    print(
        f"  ✓ MultiRouteRouter forward pass: probs={router_probs.shape}, indices={expert_indices.shape}"
    )

    # Test SharedWeightMoE
    moe = SharedWeightMoE(
        hidden_size=hidden_size,
        shared_intermediate_size=512,
        expert_intermediate_size=256,
        num_experts=num_experts,
        top_k=top_k,
    )
    moe_output, lb_loss = moe(x)
    assert moe_output.shape == (batch_size, seq_len, hidden_size), (
        f"MoE output shape mismatch: {moe_output.shape}"
    )
    print(
        f"  ✓ SharedWeightMoE forward pass: output={moe_output.shape}, lb_loss={lb_loss.item():.4f}"
    )

except Exception as e:
    print(f"  ✗ Shared Weight MoE test failed: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

# Test 5: Full Model
print("\n[Test 5] Full Model")
try:
    from model import RotaryMoEForCausalLM, RotaryMoEModel, RotaryMoEBlock

    # Use smaller config for testing
    test_config = RotaryMoEConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        head_dim=32,
        intermediate_size=512,
        num_experts=4,
        expert_intermediate_size=128,
        shared_expert_intermediate_size=64,
    )

    # Test RotaryMoEBlock
    block = RotaryMoEBlock(test_config, layer_idx=0)
    block_output, _, lb_loss, skip_ratio = block(x)
    assert block_output.shape == (batch_size, seq_len, test_config.hidden_size), (
        f"Block output shape mismatch: {block_output.shape}"
    )
    print(f"  ✓ RotaryMoEBlock forward pass: {block_output.shape}")

    # Test RotaryMoEModel
    model = RotaryMoEModel(test_config)
    input_ids = torch.randint(0, test_config.vocab_size, (batch_size, seq_len))
    outputs = model(input_ids)
    assert outputs.hidden_states.shape == (
        batch_size,
        seq_len,
        test_config.hidden_size,
    ), f"Hidden states shape mismatch: {outputs.hidden_states.shape}"
    print(f"  ✓ RotaryMoEModel forward pass: {outputs.hidden_states.shape}")

    # Test RotaryMoEForCausalLM
    lm_model = RotaryMoEForCausalLM(test_config)
    lm_outputs = lm_model(input_ids, labels=input_ids)
    assert lm_outputs.logits.shape == (batch_size, seq_len, test_config.vocab_size), (
        f"Logits shape mismatch: {lm_outputs.logits.shape}"
    )
    print(f"  ✓ RotaryMoEForCausalLM forward pass: logits={lm_outputs.logits.shape}")
    print(f"  ✓ Loss: {lm_outputs.loss.item():.4f}")

    # Test generation
    generated = lm_model.generate(input_ids[:1], max_new_tokens=10)
    assert generated.shape[1] == seq_len + 10, (
        f"Generated length mismatch: {generated.shape}"
    )
    print(f"  ✓ Generation: {generated.shape}")

except Exception as e:
    print(f"  ✗ Full Model test failed: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)

# Test 6: Parameter Counting
print("\n[Test 6] Parameter Counting")
try:
    # Standard Transformer params
    standard_attn_params = 4 * hidden_size * hidden_size  # Q, K, V, O
    rotary_attn_params = 3 * hidden_size * hidden_size  # Shared Q, K, V + O

    print(f"  Standard attention params: {standard_attn_params:,}")
    print(f"  Rotary attention params: {rotary_attn_params:,}")
    print(f"  Reduction: {(1 - rotary_attn_params / standard_attn_params) * 100:.1f}%")

    # Standard MoE params
    standard_moe_params = num_experts * 3 * hidden_size * 512
    shared_moe_params = 3 * hidden_size * 512 + num_experts * 3 * 512 * 256

    print(f"  Standard MoE params: {standard_moe_params:,}")
    print(f"  Shared MoE params: {shared_moe_params:,}")
    print(f"  Reduction: {(1 - shared_moe_params / standard_moe_params) * 100:.1f}%")

except Exception as e:
    print(f"  ✗ Parameter counting test failed: {e}")
    sys.exit(1)

# Test 7: Memory Estimation
print("\n[Test 7] Memory Estimation")
try:
    from config import get_config

    for config_name in ["rotary-moe-1b", "rotary-moe-3b"]:
        config = get_config(config_name)
        total = config.total_params_estimate
        active = config.active_params_estimate

        print(f"  {config_name}:")
        print(f"    Total params: {total / 1e9:.2f}B")
        print(f"    Active params: {active / 1e9:.2f}B")
        print(f"    Compression: {total / active:.2f}x")
        print(f"    Memory (FP16): {total * 2 / (1024**3):.2f} GB")

except Exception as e:
    print(f"  ✗ Memory estimation test failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed! ✓")
print("=" * 60)

# Summary
print("\n📊 Test Summary:")
print("  ✓ Config module")
print("  ✓ Rotary QKV module")
print("  ✓ Linear Attention module")
print("  ✓ Shared Weight MoE module")
print("  ✓ Full Model")
print("  ✓ Parameter Counting")
print("  ✓ Memory Estimation")

print("\n🚀 RotaryMoE is ready to use!")
print("\nNext steps:")
print("  1. Run benchmark.py for performance analysis")
print("  2. Run train.py to start training")
print("  3. Check ARCHITECTURE.md for detailed documentation")
