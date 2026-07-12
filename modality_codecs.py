"""
模态编解码器 (Codecs)
将图像/音频 编码为离散token (VQ), 再从离散token解码为原始模态
采用 VQ-VAE 风格的向量量化

设计原则(第一性原理):
- 多模态统一自回归要求所有模态都被离散化为token序列
- VQ-VAE 是将连续信号离散化的最简且有效方案
- 编解码器与骨干解耦: 骨干只看token, codec负责连续<->离散转换
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from multimodal_config import MultimodalConfig


class VectorQuantizer(nn.Module):
    """向量量化层 (EMA 更新版, 训练稳定)

    将连续向量映射到最近邻codebook向量, 输出离散code索引
    使用 straight-through gradient estimator
    """

    def __init__(self, num_codes: int, code_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost

        self.codebook = nn.Parameter(torch.randn(num_codes, code_dim) * 0.02)
        # EMA 统计量
        self.register_buffer("ema_cluster_size", torch.ones(num_codes))
        self.register_buffer("ema_w", self.codebook.data.clone())
        self.decay = 0.99

    def forward(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: [B, D] 连续向量
        Returns:
            z_q: 量化后向量 [B, D] (与z同形, straight-through)
            codes: 离散code索引 [B]
            vq_loss: 量化损失
        """
        # 计算距离: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z·e
        d = (
            z.pow(2).sum(dim=-1, keepdim=True)
            + self.codebook.pow(2).sum(dim=-1)
            - 2 * z @ self.codebook.t()
        )  # [B, num_codes]
        codes = torch.argmin(d, dim=-1)  # [B]
        z_q = self.codebook[codes]  # [B, D]

        # EMA 更新 codebook (仅训练)
        if self.training:
            one_hot = F.one_hot(codes, self.num_codes).float()  # [B, num_codes]
            cluster_size = one_hot.sum(dim=0)  # [num_codes]
            embed_sum = one_hot.t() @ z  # [num_codes, D]

            self.ema_cluster_size.mul_(self.decay).add_(
                cluster_size, alpha=1 - self.decay
            )
            self.ema_w.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

            n = self.ema_cluster_size.sum()
            smoothed = (
                (self.ema_cluster_size + 1e-5)
                / (n + self.num_codes * 1e-5)
            ).unsqueeze(1)
            self.codebook.data.copy_(self.ema_w / smoothed)

        # straight-through
        vq_loss = F.mse_loss(z_q.detach(), z) * self.commitment_cost
        z_q_st = z + (z_q - z).detach()
        return z_q_st, codes, vq_loss

    def embed(self, codes: torch.Tensor) -> torch.Tensor:
        """code索引 -> embedding向量"""
        return self.codebook[codes]


# ============================================================
# 图像 VQ Codec
# ============================================================
class ImageEncoder(nn.Module):
    """图像编码器: patch embedding + 轻量transformer -> 连续向量序列"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_size = cfg.image_patch_size
        self.patch_dim = cfg.image_patch_size * cfg.image_patch_size * cfg.image_channels

        self.patch_proj = nn.Linear(self.patch_dim, cfg.image_hidden_size)
        self.pos_embed = nn.Parameter(
            torch.randn(1, cfg.image_max_tokens, cfg.image_hidden_size) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.image_hidden_size,
            nhead=4,
            dim_feedforward=cfg.image_hidden_size * 4,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.image_num_layers
        )
        self.to_code = nn.Linear(cfg.image_hidden_size, cfg.image_codebook_dim)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            images: [B, C, H, W]
        Returns:
            z: [B, num_patches, code_dim] 连续向量
            num_patches: patch数量
        """
        B, C, H, W = images.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, f"图像尺寸须被patch{p}整除, got {H}x{W}"

        # 切patch: [B, C, H, W] -> [B, num_patches, patch_dim]
        patches = images.unfold(2, p, p).unfold(3, p, p)  # [B, C, nH, nW, p, p]
        patches = patches.contiguous().view(B, C, -1, p * p)  # [B, C, num_patches, p*p]
        patches = patches.permute(0, 2, 1, 3).contiguous()  # [B, num_patches, C, p*p]
        num_patches = patches.shape[1]
        patches = patches.view(B, num_patches, -1)  # [B, num_patches, C*p*p]

        x = self.patch_proj(patches)  # [B, num_patches, hidden]
        x = x + self.pos_embed[:, :num_patches]
        x = self.transformer(x)
        z = self.to_code(x)  # [B, num_patches, code_dim]
        return z, num_patches


class ImageDecoder(nn.Module):
    """图像解码器: codebook向量 -> transformer -> patch重建"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_size = cfg.image_patch_size
        self.patch_dim = cfg.image_patch_size * cfg.image_patch_size * cfg.image_channels

        self.from_code = nn.Linear(cfg.image_codebook_dim, cfg.image_hidden_size)
        self.pos_embed = nn.Parameter(
            torch.randn(1, cfg.image_max_tokens, cfg.image_hidden_size) * 0.02
        )

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.image_hidden_size,
            nhead=4,
            dim_feedforward=cfg.image_hidden_size * 4,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            decoder_layer, num_layers=cfg.image_num_layers
        )
        self.to_patch = nn.Linear(cfg.image_hidden_size, self.patch_dim)

    def forward(self, z_q: torch.Tensor, num_patches: int, H: int, W: int) -> torch.Tensor:
        """
        Args:
            z_q: [B, num_patches, code_dim]
        Returns:
            images: [B, C, H, W]
        """
        B = z_q.shape[0]
        p = self.patch_size
        x = self.from_code(z_q) + self.pos_embed[:, :num_patches]
        x = self.transformer(x)
        patches = self.to_patch(x)  # [B, num_patches, C*p*p]

        nH, nW = H // p, W // p
        patches = patches.view(B, nH, nW, self.cfg.image_channels, p, p)
        images = patches.permute(0, 3, 1, 4, 2, 5).contiguous()
        images = images.view(B, self.cfg.image_channels, H, W)
        return images


class ImageCodec(nn.Module):
    """图像 VQ Codec: 图像 <-> 离散token"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ImageEncoder(cfg)
        self.decoder = ImageDecoder(cfg)
        self.quantizer = VectorQuantizer(
            cfg.image_vocab_size, cfg.image_codebook_dim
        )

    def encode(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """图像 -> 离散code [B, num_patches] + 重建损失"""
        z, num_patches = self.encoder(images)
        B, N, D = z.shape
        z_flat = z.reshape(B * N, D)
        z_q, codes, vq_loss = self.quantizer(z_flat)
        return codes.view(B, N), vq_loss, num_patches, z_q.view(B, N, D)

    def decode(self, codes: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """离散code -> 图像 [B, C, H, W]

        codes长度可与 H*W/(p*p) 不一致: 自动pad(0)或截断以匹配网格,
        保证自回归生成任意长度token均可解码
        """
        B, N = codes.shape
        p = self.cfg.image_patch_size
        nH, nW = H // p, W // p
        grid = nH * nW
        if N < grid:
            pad = torch.zeros(B, grid - N, dtype=codes.dtype, device=codes.device)
            codes = torch.cat([codes, pad], dim=1)
        elif N > grid:
            codes = codes[:, :grid]
        z_q = self.quantizer.embed(codes.reshape(-1)).view(B, grid, -1)
        return self.decoder(z_q, grid, H, W)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练用: 返回重建图像, codes, 总损失(重建+vq)"""
        B, C, H, W = images.shape
        codes, vq_loss, num_patches, z_q = self.encode(images)
        recon = self.decoder(z_q, num_patches, H, W)
        recon_loss = F.mse_loss(recon, images)
        return recon, codes, recon_loss + vq_loss


# ============================================================
# 音频 VQ Codec
# ============================================================
class AudioEncoder(nn.Module):
    """音频编码器: 1D conv 下采样 -> 连续向量序列 (帧级)"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        # 帧长 = sample_rate * frame_ms / 1000
        self.frame_len = int(cfg.audio_sample_rate * cfg.audio_frame_ms / 1000)

        self.conv = nn.Sequential(
            nn.Conv1d(1, cfg.audio_hidden_size, kernel_size=self.frame_len,
                      stride=self.frame_len // 2, padding=0),
            nn.GELU(),
            nn.Conv1d(cfg.audio_hidden_size, cfg.audio_hidden_size, 3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(cfg.audio_hidden_size, cfg.audio_codebook_dim)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: [B, T] 波形
        Returns:
            z: [B, num_frames, code_dim]
        """
        x = audio.unsqueeze(1)  # [B, 1, T]
        x = self.conv(x)  # [B, hidden, num_frames]
        x = x.transpose(1, 2)  # [B, num_frames, hidden]
        z = self.proj(x)
        return z


class AudioDecoder(nn.Module):
    """音频解码器: codebook向量 -> 转置卷积上采样 -> 波形"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.frame_len = int(cfg.audio_sample_rate * cfg.audio_frame_ms / 1000)
        self.hop = self.frame_len // 2

        self.from_proj = nn.Linear(cfg.audio_codebook_dim, cfg.audio_hidden_size)
        self.conv = nn.Sequential(
            nn.Conv1d(cfg.audio_hidden_size, cfg.audio_hidden_size, 3, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(
                cfg.audio_hidden_size, 1,
                kernel_size=self.frame_len, stride=self.hop, padding=0,
            ),
        )

    def forward(self, z_q: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Args:
            z_q: [B, num_frames, code_dim]
            target_len: 目标波形长度
        Returns:
            audio: [B, T]
        """
        x = self.from_proj(z_q)  # [B, num_frames, hidden]
        x = x.transpose(1, 2)  # [B, hidden, num_frames]
        x = self.conv(x)  # [B, 1, T']
        x = x.squeeze(1)
        if x.shape[-1] >= target_len:
            x = x[..., :target_len]
        else:
            x = F.pad(x, (0, target_len - x.shape[-1]))
        return x


class AudioCodec(nn.Module):
    """音频 VQ Codec: 波形 <-> 离散token"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = AudioEncoder(cfg)
        self.decoder = AudioDecoder(cfg)
        self.quantizer = VectorQuantizer(
            cfg.audio_vocab_size, cfg.audio_codebook_dim
        )

    def encode(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """波形 -> 离散code [B, num_frames] + vq_loss + z_q"""
        z = self.encoder(audio)  # [B, F, D]
        B, F_, D = z.shape
        z_flat = z.reshape(B * F_, D)
        z_q, codes, vq_loss = self.quantizer(z_flat)
        return codes.view(B, F_), vq_loss, z_q.view(B, F_, D)

    def decode(self, codes: torch.Tensor, target_len: int) -> torch.Tensor:
        """离散code -> 波形 [B, T]"""
        B, F_ = codes.shape
        z_q = self.quantizer.embed(codes.reshape(-1)).view(B, F_, -1)
        return self.decoder(z_q, target_len)

    def forward(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练用"""
        T = audio.shape[-1]
        codes, vq_loss, z_q = self.encode(audio)
        recon = self.decoder(z_q, T)
        recon_loss = F.mse_loss(recon, audio)
        return recon, codes, recon_loss + vq_loss


# ============================================================
# 统一Codec容器
# ============================================================
class MultimodalCodecs(nn.Module):
    """统一管理图像/音频 codec (文本用tokenizer, 无需神经网络)"""

    def __init__(self, cfg: MultimodalConfig):
        super().__init__()
        self.cfg = cfg
        self.image_codec = ImageCodec(cfg)
        self.audio_codec = AudioCodec(cfg)

    def encode_image(self, images: torch.Tensor):
        return self.image_codec.encode(images)

    def decode_image(self, codes: torch.Tensor, H: int, W: int):
        return self.image_codec.decode(codes, H, W)

    def encode_audio(self, audio: torch.Tensor):
        return self.audio_codec.encode(audio)

    def decode_audio(self, codes: torch.Tensor, target_len: int):
        return self.audio_codec.decode(codes, target_len)


if __name__ == "__main__":
    from multimodal_config import get_multimodal_config

    cfg = get_multimodal_config("rotary-moe-mm-tiny")

    # 测试图像codec
    print("=== Image Codec ===")
    img = torch.randn(2, 3, 64, 64)
    codec = ImageCodec(cfg)
    codes, vq_loss, N, z_q = codec.encode(img)
    print(f"input: {img.shape} -> codes: {codes.shape}, vq_loss: {vq_loss.item():.4f}")
    recon = codec.decode(codes, 64, 64)
    print(f"recon: {recon.shape}")

    recon2, codes2, loss2 = codec(img)
    print(f"full forward loss: {loss2.item():.4f}")

    # 测试音频codec
    print("\n=== Audio Codec ===")
    aud = torch.randn(2, 16000)
    acodec = AudioCodec(cfg)
    codes, vq_loss, z_q = acodec.encode(aud)
    print(f"input: {aud.shape} -> codes: {codes.shape}, vq_loss: {vq_loss.item():.4f}")
    recon = acodec.decode(codes, 16000)
    print(f"recon: {recon.shape}")

    print("\nAll codec tests passed!")
