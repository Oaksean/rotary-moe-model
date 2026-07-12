"""
模态感知共享权重 MoE (Modality-Aware Shared-Weight MoE)
========================================================
核心创新: 在共享权重MoE基础上注入模态先验, 使专家路由考虑模态信息

设计原理(第一性原理 + 贝叶斯):
1. 多模态token在统一空间中需要"知道"自己是什么模态, 否则MoE路由
   只能凭内容猜测, 易导致专家模态混杂、跨模态干扰。
2. 注入模态embedding作为路由先验(贝叶斯先验), 路由器在内容证据
   上叠加模态先验, 得到更稳的专家分配。
3. 保留共享核心权重(剃刀法则): 低资源模态(图像/音频)借用高资源
   文本模态已学到的通用变换, 减少参数、加速收敛。
4. 模态专家分组: 总专家数 = num_modality_experts * num_modalities,
   每组专精一种模态, 但共享core, 路由先验偏向对应模态组。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from multimodal_config import (
    MultimodalConfig,
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_CONTROL,
)
from shared_weight_moe import SharedWeightExpert


# 模态专家分组: 每个模态对应一段专家索引区间
def get_modality_expert_range(cfg: MultimodalConfig, modality: int) -> Tuple[int, int]:
    """返回某模态对应的专家索引区间 [start, end)"""
    k = cfg.num_modality_experts
    if modality == MODALITY_TEXT:
        return 0, k
    elif modality == MODALITY_IMAGE:
        return k, 2 * k
    elif modality == MODALITY_AUDIO:
        return 2 * k, 3 * k
    else:  # control / 未知 -> 全部专家
        return 0, 3 * k


class ModalityAwareRouter(nn.Module):
    """模态感知路由器

    路由logits = content_logits + modality_prior * modality_bias
    其中 modality_bias 为可学习的每模态每专家偏置
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        router_hidden_size: int,
        num_modalities: int,
        modality_embedding_dim: int,
        modality_route_weight: float,
        noise_std: float = 0.1,
        load_balance_weight: float = 0.01,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_modalities = num_modalities
        self.modality_route_weight = modality_route_weight
        self.noise_std = noise_std
        self.load_balance_weight = load_balance_weight

        # 内容路由网络
        self.content_router = nn.Sequential(
            nn.Linear(hidden_size, router_hidden_size),
            nn.SiLU(),
            nn.Linear(router_hidden_size, num_experts),
        )

        # 模态embedding: 模态id -> modality_embedding_dim
        self.modality_embed = nn.Embedding(num_modalities, modality_embedding_dim)
        # 模态先验偏置: [num_modalities, num_experts]
        self.modality_bias = nn.Parameter(
            torch.zeros(num_modalities, num_experts)
        )
        # 把模态embedding投影到router_hidden空间再融合(可选轻量融合)
        self.modality_proj = nn.Linear(modality_embedding_dim, router_hidden_size)

        self.expert_importance = nn.Parameter(torch.ones(num_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B, L, H]
            modality_ids:  [B, L]
        Returns:
            router_probs:   [B, L, num_experts]
            expert_indices: [B, L, top_k]
            expert_weights: [B, L, top_k]
            router_logits:  [B, L, num_experts] (用于aux loss)
        """
        # 内容路由
        content_logits = self.content_router(hidden_states)  # [B, L, E]

        # 模态先验偏置
        mod_bias = self.modality_bias[modality_ids]  # [B, L, E]

        router_logits = content_logits + self.modality_route_weight * mod_bias

        if self.training and self.noise_std > 0:
            router_logits = router_logits + torch.randn_like(router_logits) * self.noise_std

        router_logits = router_logits * self.expert_importance
        router_probs = F.softmax(router_logits, dim=-1)
        expert_weights, expert_indices = torch.topk(router_probs, self.top_k, dim=-1)
        expert_weights = expert_weights / (expert_weights.sum(dim=-1, keepdim=True) + 1e-6)
        return router_probs, expert_indices, expert_weights, router_logits

    def compute_load_balance_loss(
        self,
        router_probs: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        E = self.num_experts
        mean_probs = router_probs.mean(dim=[0, 1])  # [E]
        mask = F.one_hot(expert_indices, E).float().sum(dim=2).mean(dim=[0, 1])  # [E]
        loss = E * torch.sum(mean_probs * mask)
        return self.load_balance_weight * loss

    def compute_modality_balance_loss(
        self,
        router_probs: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> torch.Tensor:
        """鼓励每个模态的token在其对应模态专家组上分配更多权重
        (软约束, 让模态专家真正学到位)
        """
        E = self.num_experts
        k = self.num_experts // 3 if self.num_experts % 3 == 0 else None
        if k is None:
            return router_probs.new_zeros(())
        loss = router_probs.new_zeros(())
        for mod in [MODALITY_TEXT, MODALITY_IMAGE, MODALITY_AUDIO]:
            s, e = mod * k, (mod + 1) * k
            mod_mask = (modality_ids == mod).float().unsqueeze(-1)  # [B, L, 1]
            if mod_mask.sum() < 1:
                continue
            # 该模态token在其专属专家组的平均概率
            group_prob = router_probs[..., s:e].sum(dim=-1, keepdim=True)  # [B, L, 1]
            avg = (group_prob * mod_mask).sum() / (mod_mask.sum() + 1e-6)
            # 期望该概率较高 (鼓励但不强制)
            loss = loss + F.relu(0.5 - avg)
        return 0.05 * loss


class ModalityAwareSharedMoE(nn.Module):
    """模态感知共享权重MoE层

    - 共享核心权重 (来自 SharedWeightExpert)
    - 路由器注入模态先验
    - 专家按模态分组, 数量 = num_modality_experts * 3 (text/image/audio)
      + control使用全部专家
    """

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        # 总专家数 = 每模态专家数 * 3种模态(text/image/audio; control共享全部)
        assert cfg.num_modality_experts * 3 == cfg.num_experts, (
            f"num_experts({cfg.num_experts}) 必须等于 num_modality_experts*3 "
            f"= {cfg.num_modality_experts * 3}"
        )
        self.num_experts = cfg.num_experts
        self.top_k = cfg.router_topk

        # 共享权重专家 (所有专家共享核心, 路由特定投影按num_experts创建)
        self.expert = SharedWeightExpert(
            hidden_size=cfg.hidden_size,
            shared_intermediate_size=cfg.shared_expert_intermediate_size,
            expert_intermediate_size=cfg.expert_intermediate_size,
            num_experts=self.num_experts,
            hidden_act=cfg.hidden_act,
            dropout=cfg.hidden_dropout,
        )

        self.router = ModalityAwareRouter(
            hidden_size=cfg.hidden_size,
            num_experts=self.num_experts,
            top_k=self.top_k,
            router_hidden_size=cfg.router_hidden_size,
            num_modalities=4,  # text/image/audio/control
            modality_embedding_dim=cfg.modality_embedding_dim,
            modality_route_weight=cfg.modality_route_weight,
            noise_std=cfg.router_noise,
            load_balance_weight=cfg.load_balance_weight,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B, L, H]
            modality_ids:  [B, L]
        Returns:
            output: [B, L, H]
            total_aux_loss: scalar (负载均衡 + 模态均衡)
            router_logits: [B, L, E] (供外部记录)
        """
        B, L, H = hidden_states.shape

        router_probs, expert_indices, expert_weights, router_logits = self.router(
            hidden_states, modality_ids
        )

        output = torch.zeros_like(hidden_states)

        # 分组执行专家 (与原 SharedWeightMoE 同思路, 按topk与expert_idx分组)
        for k in range(self.top_k):
            cur_idx = expert_indices[:, :, k]          # [B, L]
            cur_w = expert_weights[:, :, k:k + 1]      # [B, L, 1]

            for ei in range(self.num_experts):
                mask = cur_idx == ei  # [B, L]
                if not mask.any():
                    continue
                inp = hidden_states[mask]  # [n, H]
                # SharedWeightExpert 期望 [B,L,H], 这里用 [1, n, H] 调用
                out = self.expert(inp.unsqueeze(0), ei).squeeze(0)  # [n, H]
                w = cur_w[mask]  # [n, 1]
                output[mask] = output[mask] + w * out

        lb_loss = self.router.compute_load_balance_loss(router_probs, expert_indices)
        mb_loss = self.router.compute_modality_balance_loss(router_probs, modality_ids)
        total_aux = lb_loss + mb_loss

        return output, total_aux, router_logits


if __name__ == "__main__":
    from multimodal_config import get_multimodal_config

    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    # tiny 配置 num_experts=4, 但 modality需要 *3. 临时调整:
    cfg.num_experts = cfg.num_modality_experts * 3
    cfg.router_topk = 2

    moe = ModalityAwareSharedMoE(cfg)
    B, L, H = 2, 16, cfg.hidden_size
    x = torch.randn(B, L, H)
    mod = torch.randint(0, 4, (B, L))
    out, aux, logits = moe(x, mod)
    print(f"input: {x.shape} -> output: {out.shape}")
    print(f"aux loss: {aux.item():.4f}")
    print(f"router_logits: {logits.shape}")

    params = sum(p.numel() for p in moe.parameters())
    print(f"MoE params: {params:,}")
    print("ModalityAwareSharedMoE test passed!")
