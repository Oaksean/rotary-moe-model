"""
RotaryMoE-MM: Any-to-Any 多模态大模型
======================================
统一离散token自回归架构 + 模态感知共享权重MoE

  输入(文本/图像/音频) -> MultimodalEncoder -> 统一token序列
        -> RotaryMoE-MM 骨干(旋转QKV + 线性注意力 + 模态感知MoE)
        -> 统一词表logits
        -> 自回归生成 -> MultimodalDecoder -> 输出(文本/图像/音频)

支持任意模态输入 -> 任意模态输出 (any-to-any)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from multimodal_config import (
    MultimodalConfig,
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_CONTROL,
)
from linear_attention import HybridAttention
from rotary_qkv import RotaryMultiHeadAttention
from modality_moe import ModalityAwareSharedMoE
from shared_weight_moe import DynamicDepthGate


@dataclass
class MultimodalOutput:
    logits: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    aux_loss: Optional[torch.Tensor] = None       # MoE 负载/模态均衡损失
    router_logits: Optional[List[torch.Tensor]] = None
    loss: Optional[torch.Tensor] = None
    codec_loss: Optional[torch.Tensor] = None     # VQ 重建损失(可选, 训练时)


# ============================================================
# Embedding
# ============================================================
class MultimodalEmbedding(nn.Module):
    """统一token embedding + 位置编码 + 模态embedding注入"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.word_embeddings = nn.Embedding(cfg.total_vocab_size, cfg.hidden_size)
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        # 模态embedding: 注入到hidden states, 帮助注意力层感知模态
        self.modality_embeddings = nn.Embedding(4, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.hidden_dropout)

        nn.init.normal_(self.word_embeddings.weight, std=cfg.initializer_range)
        nn.init.normal_(self.position_embeddings.weight, std=cfg.initializer_range)
        nn.init.normal_(self.modality_embeddings.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        modality_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        inject_modality: bool = True,
    ) -> torch.Tensor:
        B, L = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, -1)

        word = self.word_embeddings(input_ids)
        pos = self.position_embeddings(position_ids)
        h = word + pos
        if inject_modality and self.cfg.inject_modality_embedding:
            mod = self.modality_embeddings(modality_ids)
            h = h + mod
        return self.dropout(h)


# ============================================================
# Transformer Block (模态感知)
# ============================================================
class MultimodalBlock(nn.Module):
    def __init__(self, cfg: MultimodalConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx

        self.input_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        # 注意力: 复用现有模块
        if cfg.use_linear_attention:
            self.attention = HybridAttention(
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.linear_attention_ratio,
                cfg.feature_map,
                cfg.sparse_block_size,
                cfg.sparse_local_window,
                cfg.attention_dropout,
            )
        else:
            self.attention = RotaryMultiHeadAttention(
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.max_position_embeddings,
                cfg.rotation_strategy,
                cfg.attention_dropout,
            )

        # FFN: 模态感知MoE 或 标准FFN
        if cfg.use_moe and cfg.use_modality_moe:
            self.ffn = ModalityAwareSharedMoE(cfg)
        elif cfg.use_moe:
            from shared_weight_moe import SharedWeightMoE
            self.ffn = SharedWeightMoE(
                cfg.hidden_size,
                cfg.shared_expert_intermediate_size,
                cfg.expert_intermediate_size,
                cfg.num_experts,
                cfg.router_topk,
                cfg.router_hidden_size,
                cfg.hidden_act,
                cfg.router_noise,
                cfg.load_balance_weight,
                cfg.hidden_dropout,
            )
        else:
            self.ffn = nn.Sequential(
                nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
                nn.Dropout(cfg.hidden_dropout),
            )

        if cfg.use_dynamic_depth:
            self.depth_gate = DynamicDepthGate(
                cfg.hidden_size, cfg.depth_gate_hidden_size, cfg.depth_threshold
            )
        self.dropout = nn.Dropout(cfg.hidden_dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        modality_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states
        aux = hidden_states.new_zeros(())

        # 动态深度门控: 对达到min_active_layers之后的层, 用门控分数缩放输入
        # (软门控, 残差保留信息; 门控分数过低时直接返回残差实现"跳过")
        if self.cfg.use_dynamic_depth and self.layer_idx >= self.cfg.min_active_layers:
            gated, skip_ratio = self.depth_gate(hidden_states)
            if float(skip_ratio) > 0.9:
                return residual, aux, None
            hidden_states = gated  # 门控后的输入送入注意力

        # 注意力
        h = self.input_layernorm(hidden_states)
        if isinstance(self.attention, HybridAttention):
            h = self.attention(h, attention_mask)
        else:
            h, _ = self.attention(h, self.layer_idx, attention_mask, None, False)
        h = self.dropout(h)
        hidden_states = residual + h

        # FFN / MoE
        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        if isinstance(self.ffn, ModalityAwareSharedMoE):
            h, aux, router_logits = self.ffn(h, modality_ids)
        elif hasattr(self.ffn, "router"):  # SharedWeightMoE
            h, lb = self.ffn(h)
            aux = lb
            router_logits = None
        else:
            h = self.ffn(h)
            router_logits = None
        hidden_states = residual + h
        return hidden_states, aux, router_logits


# ============================================================
# Backbone
# ============================================================
class MultimodalBackbone(nn.Module):
    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = MultimodalEmbedding(cfg)
        self.layers = nn.ModuleList(
            [MultimodalBlock(cfg, i) for i in range(cfg.num_hidden_layers)]
        )
        self.final_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        cfg = self.cfg
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=cfg.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=cfg.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        modality_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        h = self.embedding(input_ids, modality_ids, position_ids)

        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(h.dtype)
            mask = (1.0 - mask) * torch.finfo(h.dtype).min
        else:
            mask = None

        total_aux = h.new_zeros(())
        router_logits_list = []
        for layer in self.layers:
            h, aux, rl = layer(h, modality_ids, mask)
            total_aux = total_aux + aux
            if rl is not None:
                router_logits_list.append(rl)

        h = self.final_layernorm(h)
        return h, total_aux / max(1, len(self.layers)), router_logits_list


# ============================================================
# Any-to-Any 模型
# ============================================================
class RotaryMoEMM(nn.Module):
    """RotaryMoE-MM: Any-to-Any 多模态大模型"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = MultimodalBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.total_vocab_size, bias=False)
        # 权重绑定
        self.lm_head.weight = self.backbone.embedding.word_embeddings.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        modality_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        codec_loss: Optional[torch.Tensor] = None,
    ) -> MultimodalOutput:
        h, aux, router_logits = self.backbone(
            input_ids, modality_ids, attention_mask, position_ids
        )
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # 忽略pad (-100)
            ce = F.cross_entropy(
                shift_logits.view(-1, self.cfg.total_vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = ce + aux
            if codec_loss is not None:
                loss = loss + codec_loss

        return MultimodalOutput(
            logits=logits,
            hidden_states=h,
            aux_loss=aux,
            router_logits=router_logits,
            loss=loss,
            codec_loss=codec_loss,
        )

    # ============================================================
    # 生成
    # ============================================================
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        modality_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        target_modality: Optional[int] = None,
        stop_at_modality_end: bool = True,
    ) -> torch.Tensor:
        """自回归生成

        Args:
            target_modality: 期望生成的目标模态. 若指定, 在生成期间对logits
                做模态约束(只采样该模态token + 必要控制token), 并在遇到
                该模态结束控制token时停止.
        """
        self.eval()
        cfg = self.cfg
        device = input_ids.device
        cur_ids = input_ids
        cur_mod = modality_ids

        # 对图像/音频目标模态, 强制先发出模态起始控制token, 保证输出结构可被解码器解析
        forced_start_id = None
        if target_modality == MODALITY_IMAGE:
            forced_start_id = cfg.control_token_id(cfg.ctrl_img_start)
        elif target_modality == MODALITY_AUDIO:
            forced_start_id = cfg.control_token_id(cfg.ctrl_aud_start)

        if forced_start_id is not None:
            start_tok = torch.full(
                (cur_ids.shape[0], 1), forced_start_id, dtype=torch.long, device=device
            )
            start_mod = torch.full(
                (cur_ids.shape[0], 1), MODALITY_CONTROL, dtype=torch.long, device=device
            )
            cur_ids = torch.cat([cur_ids, start_tok], dim=1)
            cur_mod = torch.cat([cur_mod, start_mod], dim=1)

        for step in range(max_new_tokens):
            out = self.forward(cur_ids, cur_mod)
            logits = out.logits[:, -1, :] / max(temperature, 1e-6)

            # 模态约束 (起始token已发出, 后续step>0不允许再发起始token)
            if target_modality is not None:
                logits = self._apply_modality_constraint(
                    logits, target_modality, step + (1 if forced_start_id else 0)
                )

            # top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            # top-p
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumprobs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                # 在已排序张量上直接布尔掩码, 再散回原顺序
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = logits.scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)  # [B,1]

            # 决定下一个token的模态标签
            next_mod = self._infer_next_modality(next_tok, target_modality)

            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_mod = torch.cat([cur_mod, next_mod], dim=1)

            # 停止条件
            if stop_at_modality_end and target_modality is not None:
                end_id = self._modality_end_id(target_modality)
                if end_id is not None and (next_tok == end_id).all():
                    break
            if (next_tok == cfg.control_token_id(cfg.ctrl_eos)).all():
                break

        return cur_ids

    def _apply_modality_constraint(
        self, logits: torch.Tensor, target_modality: int, step: int
    ) -> torch.Tensor:
        """对logits施加模态约束: 只允许目标模态token + 边界控制token"""
        cfg = self.cfg
        V = cfg.total_vocab_size
        allowed = torch.full((V,), float("-inf"), device=logits.device)

        if target_modality == MODALITY_TEXT:
            allowed[: cfg.text_vocab_size] = 0
            # 允许eos
            allowed[cfg.control_token_id(cfg.ctrl_eos)] = 0
        elif target_modality == MODALITY_IMAGE:
            s, e = cfg.image_vocab_start, cfg.audio_vocab_start
            allowed[s:e] = 0
            allowed[cfg.control_token_id(cfg.ctrl_img_end)] = 0
            # 第0步允许 img_start
            if step == 0:
                allowed[cfg.control_token_id(cfg.ctrl_img_start)] = 0
        elif target_modality == MODALITY_AUDIO:
            s, e = cfg.audio_vocab_start, cfg.control_vocab_start
            allowed[s:e] = 0
            allowed[cfg.control_token_id(cfg.ctrl_aud_end)] = 0
            if step == 0:
                allowed[cfg.control_token_id(cfg.ctrl_aud_start)] = 0

        return logits + allowed

    def _infer_next_modality(
        self, next_tok: torch.Tensor, target_modality: Optional[int]
    ) -> torch.Tensor:
        """根据token id推断其模态标签"""
        cfg = self.cfg
        out = []
        for b in range(next_tok.shape[0]):
            tid = int(next_tok[b].item())
            out.append(cfg.modality_of_token(tid))
        return torch.tensor(out, dtype=torch.long, device=next_tok.device).unsqueeze(1)

    def _modality_end_id(self, target_modality: int) -> Optional[int]:
        cfg = self.cfg
        if target_modality == MODALITY_IMAGE:
            return cfg.control_token_id(cfg.ctrl_img_end)
        if target_modality == MODALITY_AUDIO:
            return cfg.control_token_id(cfg.ctrl_aud_end)
        return None

    def get_num_parameters(self, non_embedding: bool = False) -> int:
        if non_embedding:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 工厂函数
# ============================================================
def create_multimodal_model(
    config_name: str = "rotary-moe-mm-small",
) -> RotaryMoEMM:
    from multimodal_config import get_multimodal_config
    cfg = get_multimodal_config(config_name)
    return RotaryMoEMM(cfg)


if __name__ == "__main__":
    print("Creating rotary-moe-mm-tiny ...")
    model = create_multimodal_model("rotary-moe-mm-tiny")
    cfg = model.cfg
    print(f"Total params: {model.get_num_parameters() / 1e6:.2f}M")
    print(f"Unified vocab: {cfg.total_vocab_size}")

    B, L = 2, 32
    input_ids = torch.randint(0, cfg.total_vocab_size, (B, L))
    modality_ids = torch.randint(0, 4, (B, L))
    labels = input_ids.clone()

    out = model(input_ids, modality_ids, labels=labels)
    print(f"logits: {out.logits.shape}")
    print(f"loss: {out.loss.item():.4f}")
    print(f"aux_loss: {out.aux_loss.item():.4f}")

    # 生成测试
    gen = model.generate(input_ids[:1], modality_ids[:1], max_new_tokens=16,
                         target_modality=MODALITY_TEXT)
    print(f"generated: {gen.shape}")
    print("RotaryMoEMM test passed!")
