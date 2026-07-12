"""
RotaryMoE Model
完整的低参数高性能大模型实现
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union
from dataclasses import dataclass

from config import RotaryMoEConfig
from rotary_qkv import RotaryMultiHeadAttention
from linear_attention import HybridAttention, CausalLinearAttention
from shared_weight_moe import SharedWeightMoE, DynamicDepthGate


@dataclass
class RotaryMoEOutput:
    """模型输出"""

    logits: Optional[torch.Tensor] = None
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    hidden_states: Optional[torch.Tensor] = None
    load_balance_loss: Optional[torch.Tensor] = None
    skip_ratios: Optional[List[float]] = None
    loss: Optional[torch.Tensor] = None


class RotaryMoEEmbedding(nn.Module):
    """
    词嵌入 + 位置编码
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_position_embeddings: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.dropout = nn.Dropout(dropout)

        # 初始化
        nn.init.normal_(self.word_embeddings.weight, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            input_ids: [batch, seq_len]
            position_ids: [batch, seq_len]

        Returns:
            embeddings: [batch, seq_len, hidden_size]
        """
        batch_size, seq_len = input_ids.shape

        if position_ids is None:
            position_ids = (
                torch.arange(seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)

        embeddings = word_embeds + position_embeds
        embeddings = self.dropout(embeddings)

        return embeddings


class RotaryMoEBlock(nn.Module):
    """
    RotaryMoE Transformer块
    """

    def __init__(
        self,
        config: RotaryMoEConfig,
        layer_idx: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config

        # LayerNorm
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # 注意力层
        if config.use_linear_attention:
            self.attention = HybridAttention(
                config.hidden_size,
                config.num_attention_heads,
                config.head_dim,
                config.linear_attention_ratio,
                config.feature_map,
                config.sparse_block_size,
                config.sparse_local_window,
                config.attention_dropout,
            )
        else:
            self.attention = RotaryMultiHeadAttention(
                config.hidden_size,
                config.num_attention_heads,
                config.head_dim,
                config.max_position_embeddings,
                config.rotation_strategy,
                config.attention_dropout,
            )

        # MoE FFN
        if config.use_moe:
            self.ffn = SharedWeightMoE(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                config.expert_intermediate_size,
                config.num_experts,
                config.router_topk,
                config.router_hidden_size,
                config.hidden_act,
                config.router_noise,
                config.load_balance_weight,
                config.hidden_dropout,
            )
        else:
            # 标准FFN
            self.ffn = nn.Sequential(
                nn.Linear(config.hidden_size, config.intermediate_size, bias=False),
                nn.SiLU(),
                nn.Linear(config.intermediate_size, config.hidden_size, bias=False),
                nn.Dropout(config.hidden_dropout),
            )

        # 动态深度门控
        if config.use_dynamic_depth:
            self.depth_gate = DynamicDepthGate(
                config.hidden_size,
                config.depth_gate_hidden_size,
                config.depth_threshold,
            )

        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[
        torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, float
    ]:
        """
        前向传播

        Returns:
            hidden_states: 输出
            present_key_value: KV缓存
            load_balance_loss: 负载均衡损失
            skip_ratio: 跳过比例
        """
        residual = hidden_states
        skip_ratio = 0.0

        # 动态深度检查
        if (
            self.config.use_dynamic_depth
            and self.layer_idx >= self.config.min_active_layers
        ):
            hidden_states, skip_ratio = self.depth_gate(hidden_states)
            if skip_ratio > 0.9:
                return (
                    residual,
                    past_key_value,
                    torch.tensor(0.0, device=hidden_states.device),
                    skip_ratio,
                )

        # 注意力
        hidden_states = self.input_layernorm(hidden_states)

        if isinstance(self.attention, HybridAttention):
            hidden_states = self.attention(hidden_states, attention_mask)
            present_key_value = None
        else:
            hidden_states, present_key_value = self.attention(
                hidden_states, self.layer_idx, attention_mask, past_key_value, use_cache
            )

        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states

        # FFN / MoE
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        if isinstance(self.ffn, SharedWeightMoE):
            hidden_states, load_balance_loss = self.ffn(hidden_states)
        else:
            hidden_states = self.ffn(hidden_states)
            load_balance_loss = torch.tensor(0.0, device=hidden_states.device)

        hidden_states = residual + hidden_states

        return hidden_states, present_key_value, load_balance_loss, skip_ratio


class RotaryMoEModel(nn.Module):
    """
    RotaryMoE基础模型
    """

    def __init__(self, config: RotaryMoEConfig):
        super().__init__()
        self.config = config

        # Embedding
        self.embedding = RotaryMoEEmbedding(
            config.vocab_size,
            config.hidden_size,
            config.max_position_embeddings,
            config.hidden_dropout,
        )

        # Transformer层
        self.layers = nn.ModuleList(
            [
                RotaryMoEBlock(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # 最终LayerNorm
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 初始化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(
                module.weight, mean=0.0, std=self.config.initializer_range
            )
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(
                module.weight, mean=0.0, std=self.config.initializer_range
            )
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> RotaryMoEOutput:
        """
        前向传播

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            position_ids: [batch, seq_len]
            past_key_values: 过去的KV缓存
            use_cache: 是否使用缓存

        Returns:
            RotaryMoEOutput
        """
        batch_size, seq_len = input_ids.shape

        # Embedding
        hidden_states = self.embedding(input_ids, position_ids)

        # 准备注意力掩码
        if attention_mask is not None:
            # 扩展为4D: [batch, 1, 1, seq_len]
            attention_mask = attention_mask[:, None, None, :].to(
                dtype=hidden_states.dtype
            )
            attention_mask = (1.0 - attention_mask) * torch.finfo(
                hidden_states.dtype
            ).min

        # 初始化KV缓存
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)

        present_key_values = []
        total_load_balance_loss = 0.0
        skip_ratios = []

        # 逐层处理
        for idx, layer in enumerate(self.layers):
            hidden_states, present_kv, load_balance_loss, skip_ratio = layer(
                hidden_states,
                attention_mask,
                past_key_values[idx],
                use_cache,
            )

            present_key_values.append(present_kv)
            total_load_balance_loss = total_load_balance_loss + load_balance_loss
            skip_ratios.append(skip_ratio)

        # 最终LayerNorm
        hidden_states = self.final_layernorm(hidden_states)

        return RotaryMoEOutput(
            hidden_states=hidden_states,
            past_key_values=present_key_values if use_cache else None,
            load_balance_loss=total_load_balance_loss / len(self.layers),
            skip_ratios=skip_ratios,
        )


class RotaryMoEForCausalLM(nn.Module):
    """
    RotaryMoE因果语言模型
    """

    def __init__(self, config: RotaryMoEConfig):
        super().__init__()
        self.config = config

        # 基础模型
        self.model = RotaryMoEModel(config)

        # 语言模型头
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # 权重绑定
        self.lm_head.weight = self.model.embedding.word_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> RotaryMoEOutput:
        """
        前向传播

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            position_ids: [batch, seq_len]
            past_key_values: 过去的KV缓存
            labels: 标签 [batch, seq_len]
            use_cache: 是否使用缓存

        Returns:
            RotaryMoEOutput
        """
        # 基础模型
        outputs = self.model(
            input_ids,
            attention_mask,
            position_ids,
            past_key_values,
            use_cache,
        )

        # 语言模型头
        logits = self.lm_head(outputs.hidden_states)

        # 计算损失
        if labels is not None:
            # 移位
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # 交叉熵损失
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
            )

            # 加上负载均衡损失
            if outputs.load_balance_loss is not None:
                loss = loss + outputs.load_balance_loss

            outputs.loss = loss

        outputs.logits = logits

        return outputs

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        **kwargs,
    ) -> torch.Tensor:
        """
        文本生成

        Args:
            input_ids: 输入token IDs [batch, seq_len]
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_k: Top-K采样
            top_p: Top-P采样

        Returns:
            生成的token IDs
        """
        self.eval()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # 前向传播
                outputs = self.forward(input_ids, use_cache=True)
                logits = outputs.logits[:, -1, :] / temperature

                # Top-K
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")

                # Top-P
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )

                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                        ..., :-1
                    ].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float("-inf")

                # 采样
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # 拼接
                input_ids = torch.cat([input_ids, next_token], dim=-1)

        return input_ids

    def get_num_parameters(self, non_embedding: bool = False) -> int:
        """获取参数数量"""
        if non_embedding:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def create_model(config_name: str = "rotary-moe-3b") -> RotaryMoEForCausalLM:
    """
    创建预定义模型

    Args:
        config_name: 配置名称

    Returns:
        RotaryMoEForCausalLM模型
    """
    from config import get_config

    config = get_config(config_name)
    return RotaryMoEForCausalLM(config)


if __name__ == "__main__":
    # 测试模型
    print("Creating RotaryMoE-3B model...")
    model = create_model("rotary-moe-3b")

    # 参数统计
    total_params = model.get_num_parameters()
    print(f"Total parameters: {total_params / 1e9:.2f}B")

    # 测试前向传播
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, 32000, (batch_size, seq_len))

    print(f"\nInput shape: {input_ids.shape}")

    # 前向传播
    outputs = model(input_ids)
    print(f"Logits shape: {outputs.logits.shape}")

    # 测试生成
    print("\nGenerating text...")
    generated = model.generate(input_ids[:1], max_new_tokens=20)
    print(f"Generated shape: {generated.shape}")

    # 内存占用估算
    param_memory = total_params * 4 / (1024**3)  # FP32
    print(f"\nEstimated memory (FP32): {param_memory:.2f} GB")
    print(f"Estimated memory (FP16): {param_memory / 2:.2f} GB")
