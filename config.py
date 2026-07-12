"""
RotaryMoE Model Configuration
低参数高性能大模型配置
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class RotaryMoEConfig:
    """RotaryMoE模型配置"""

    # 基础模型参数
    vocab_size: int = 32000
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    head_dim: int = 128
    intermediate_size: int = 11008
    max_position_embeddings: int = 8192

    # Rotary QKV 参数
    use_rotary_qkv: bool = True
    rotation_angles: List[float] = field(default_factory=lambda: [0, 90, 180, 270])
    rotation_strategy: str = "layer_wise"  # layer_wise, head_wise, mixed

    # 线性注意力参数
    use_linear_attention: bool = True
    linear_attention_ratio: float = 0.5  # 线性注意力占比
    feature_map: str = "relu"  # relu, elu, softmax
    causal_conv_kernel_size: int = 4

    # 稀疏注意力参数
    use_sparse_attention: bool = True
    sparse_block_size: int = 64
    sparse_local_window: int = 256
    sparse_global_tokens: int = 1

    # MoE 参数
    use_moe: bool = True
    num_experts: int = 8
    num_experts_per_tok: int = 2
    expert_intermediate_size: int = 5504  # 共享核心权重
    shared_expert_intermediate_size: int = 2048  # 路由特定权重
    router_hidden_size: int = 256
    router_topk: int = 2
    router_noise: float = 0.1
    load_balance_weight: float = 0.01

    # 动态深度路由
    use_dynamic_depth: bool = True
    min_active_layers: int = 8
    depth_gate_hidden_size: int = 256
    depth_threshold: float = 0.5

    # 正则化
    hidden_dropout: float = 0.1
    attention_dropout: float = 0.1
    router_dropout: float = 0.1

    # 归一化
    rms_norm_eps: float = 1e-6
    use_rms_norm: bool = True

    # 激活函数
    hidden_act: str = "silu"

    # 初始化
    initializer_range: float = 0.02

    # 量化支持
    quantize: bool = False
    quantize_bits: int = 8

    # 训练参数
    gradient_checkpointing: bool = True
    use_cache: bool = True

    def __post_init__(self):
        """参数验证"""
        assert self.hidden_size % self.num_attention_heads == 0, (
            "hidden_size must be divisible by num_attention_heads"
        )
        assert self.num_experts > 0, "num_experts must be positive"
        assert self.num_experts_per_tok <= self.num_experts, (
            "num_experts_per_tok must be <= num_experts"
        )
        assert 0 <= self.linear_attention_ratio <= 1, (
            "linear_attention_ratio must be in [0, 1]"
        )

    @property
    def total_params_estimate(self) -> int:
        """估算总参数量"""
        # Embedding
        embed_params = self.vocab_size * self.hidden_size

        # 每层参数
        # QKV (with rotation sharing)
        qkv_params = 3 * self.hidden_size * self.hidden_size
        if self.use_rotary_qkv:
            qkv_params *= 0.5  # 旋转共享减少50%

        # Output projection
        out_params = self.hidden_size * self.hidden_size

        # FFN / MoE
        if self.use_moe:
            # 共享核心权重
            shared_ffn = 2 * self.hidden_size * self.shared_expert_intermediate_size
            # 路由特定权重
            route_ffn = (
                self.num_experts
                * 2
                * self.shared_expert_intermediate_size
                * self.expert_intermediate_size
            )
            ffn_params = shared_ffn + route_ffn
        else:
            ffn_params = 2 * self.hidden_size * self.intermediate_size

        layer_params = qkv_params + out_params + ffn_params
        total_params = embed_params + self.num_hidden_layers * layer_params

        return total_params

    @property
    def active_params_estimate(self) -> int:
        """估算激活参数量（推理时）"""
        if not self.use_moe:
            return self.total_params_estimate

        # MoE稀疏激活
        embed_params = self.vocab_size * self.hidden_size

        qkv_params = 3 * self.hidden_size * self.hidden_size
        if self.use_rotary_qkv:
            qkv_params *= 0.5

        out_params = self.hidden_size * self.hidden_size

        # 只激活top-k专家
        shared_ffn = 2 * self.hidden_size * self.shared_expert_intermediate_size
        active_expert_ffn = (
            self.num_experts_per_tok
            * 2
            * self.shared_expert_intermediate_size
            * self.expert_intermediate_size
        )
        ffn_params = shared_ffn + active_expert_ffn

        layer_params = qkv_params + out_params + ffn_params

        # 动态深度
        if self.use_dynamic_depth:
            avg_layers = (self.num_hidden_layers + self.min_active_layers) / 2
        else:
            avg_layers = self.num_hidden_layers

        total_active = embed_params + avg_layers * layer_params
        return int(total_active)


# 预定义配置
CONFIGS = {
    "rotary-moe-1b": RotaryMoEConfig(
        hidden_size=2048,
        num_hidden_layers=24,
        num_attention_heads=16,
        intermediate_size=5504,
        num_experts=8,
        expert_intermediate_size=1376,
    ),
    "rotary-moe-3b": RotaryMoEConfig(
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        intermediate_size=11008,
        num_experts=8,
        expert_intermediate_size=2752,
    ),
    "rotary-moe-7b": RotaryMoEConfig(
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        intermediate_size=11008,
        num_experts=16,
        expert_intermediate_size=2752,
        shared_expert_intermediate_size=4096,
    ),
    "rotary-moe-13b": RotaryMoEConfig(
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=40,
        intermediate_size=13824,
        num_experts=16,
        expert_intermediate_size=3456,
        shared_expert_intermediate_size=5120,
    ),
}


def get_config(name: str = "rotary-moe-3b") -> RotaryMoEConfig:
    """获取预定义配置"""
    if name in CONFIGS:
        return CONFIGS[name]
    raise ValueError(f"Unknown config: {name}. Available: {list(CONFIGS.keys())}")


if __name__ == "__main__":
    # 测试配置
    config = get_config("rotary-moe-3b")
    print(f"Total params: {config.total_params_estimate / 1e9:.2f}B")
    print(f"Active params: {config.active_params_estimate / 1e9:.2f}B")
    print(
        f"Compression ratio: {config.total_params_estimate / config.active_params_estimate:.2f}x"
    )
