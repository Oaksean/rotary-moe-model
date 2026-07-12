"""
多模态输入编码器
将异构模态(文本/图像/音频) 转换为统一token id序列 + 模态标签序列

输出:
- token_ids: [B, L]  统一词表中的id
- modality_ids: [B, L]  每个token所属模态(用于模态感知MoE)
- attention_mask: [B, L]

序列格式(交错多模态):
  <bos> [文本tokens] <img> [图像tokens] </img> <aud> [音频tokens] </aud> [文本tokens] <eos>
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch

from multimodal_config import (
    MultimodalConfig,
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_CONTROL,
)


@dataclass
class ModalitySegment:
    """单个模态片段"""
    modality: int            # MODALITY_TEXT / IMAGE / AUDIO
    content: torch.Tensor    # text: [L] token ids; image: [C,H,W]; audio: [T]
    # 仅用于image/audio: 原始空间尺寸(便于解码时还原)
    image_size: Optional[Tuple[int, int]] = None
    audio_len: Optional[int] = None


@dataclass
class EncodedSequence:
    """编码后的统一序列"""
    token_ids: torch.Tensor        # [B, L]
    modality_ids: torch.Tensor     # [B, L]
    attention_mask: torch.Tensor   # [B, L]
    # 元信息(用于解码端还原): 每个样本包含的图像/音频片段信息
    image_specs: List[List[dict]]  # 每个样本: [{"token_start":..,"token_end":..,"H":..,"W":..}]
    audio_specs: List[List[dict]]  # 每个样本: [{"token_start":..,"token_end":..,"T":..}]
    codec_losses: dict             # {"image_vq": tensor, "audio_vq": tensor} 训练用


class MultimodalEncoder:
    """多模态输入编码器 (无参数, 依赖codecs做量化)

    将 List[List[ModalitySegment]] (batch of sequences) 转换为统一batch张量
    """

    def __init__(self, cfg: MultimodalConfig, codecs=None):
        self.cfg = cfg
        self.codecs = codecs  # MultimodalCodecs 实例 (训练时需要, 推理时可None)

    def _encode_image_segment(self, image: torch.Tensor) -> torch.Tensor:
        """[C,H,W] -> [num_patches] token ids (image vocab range)"""
        cfg = self.cfg
        img = image.unsqueeze(0)  # [1,C,H,W]
        if self.codecs is not None:
            codes, _, _, _ = self.codecs.encode_image(img)
        else:
            # 无codec时退化为随机code (仅用于形状测试)
            num = (image.shape[-2] // cfg.image_patch_size) * (
                image.shape[-1] // cfg.image_patch_size
            )
            codes = torch.randint(0, cfg.image_vocab_size, (1, num))
        codes = codes.squeeze(0)  # [num_patches]
        # 映射到统一词表区间
        return codes + cfg.image_vocab_start

    def _encode_audio_segment(self, audio: torch.Tensor) -> torch.Tensor:
        """[T] -> [num_frames] token ids (audio vocab range)"""
        cfg = self.cfg
        aud = audio.unsqueeze(0)  # [1,T]
        if self.codecs is not None:
            codes, _, _ = self.codecs.encode_audio(aud)
        else:
            frame_len = int(cfg.audio_sample_rate * cfg.audio_frame_ms / 1000)
            hop = frame_len // 2
            num = max(1, (audio.shape[-1] - frame_len) // hop + 1)
            codes = torch.randint(0, cfg.audio_vocab_size, (1, num))
        codes = codes.squeeze(0)
        return codes + cfg.audio_vocab_start

    def encode_batch(
        self,
        batch_segments: List[List[ModalitySegment]],
        device: torch.device = None,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> EncodedSequence:
        """编码一个batch

        Args:
            batch_segments: batch中每个样本的模态片段序列
        """
        cfg = self.cfg
        if device is None:
            device = torch.device("cpu")

        batch_size = len(batch_segments)
        all_token_seqs = []
        all_modality_seqs = []
        image_specs_per_sample = []
        audio_specs_per_sample = []

        for segments in batch_segments:
            tokens = []
            modalities = []
            image_specs = []
            audio_specs = []

            if add_bos:
                tokens.append(cfg.control_token_id(cfg.ctrl_bos))
                modalities.append(MODALITY_CONTROL)

            for seg in segments:
                if seg.modality == MODALITY_TEXT:
                    t = seg.content.to(device).long()
                    tokens.extend(t.tolist())
                    modalities.extend([MODALITY_TEXT] * t.numel())

                elif seg.modality == MODALITY_IMAGE:
                    tokens.append(cfg.control_token_id(cfg.ctrl_img_start))
                    modalities.append(MODALITY_CONTROL)
                    img_tokens = self._encode_image_segment(seg.content.to(device))
                    start = len(tokens)
                    tokens.extend(img_tokens.tolist())
                    modalities.extend([MODALITY_IMAGE] * img_tokens.numel())
                    end = len(tokens)
                    tokens.append(cfg.control_token_id(cfg.ctrl_img_end))
                    modalities.append(MODALITY_CONTROL)
                    H, W = seg.image_size if seg.image_size else (
                        seg.content.shape[-2], seg.content.shape[-1]
                    )
                    image_specs.append({"token_start": start, "token_end": end, "H": H, "W": W})

                elif seg.modality == MODALITY_AUDIO:
                    tokens.append(cfg.control_token_id(cfg.ctrl_aud_start))
                    modalities.append(MODALITY_CONTROL)
                    aud_tokens = self._encode_audio_segment(seg.content.to(device))
                    start = len(tokens)
                    tokens.extend(aud_tokens.tolist())
                    modalities.extend([MODALITY_AUDIO] * aud_tokens.numel())
                    end = len(tokens)
                    tokens.append(cfg.control_token_id(cfg.ctrl_aud_end))
                    modalities.append(MODALITY_CONTROL)
                    T = seg.audio_len if seg.audio_len is not None else seg.content.shape[-1]
                    audio_specs.append({"token_start": start, "token_end": end, "T": T})

                else:
                    raise ValueError(f"Unknown modality: {seg.modality}")

            if add_eos:
                tokens.append(cfg.control_token_id(cfg.ctrl_eos))
                modalities.append(MODALITY_CONTROL)

            all_token_seqs.append(torch.tensor(tokens, dtype=torch.long, device=device))
            all_modality_seqs.append(torch.tensor(modalities, dtype=torch.long, device=device))
            image_specs_per_sample.append(image_specs)
            audio_specs_per_sample.append(audio_specs)

        # padding 对齐
        max_len = max(t.numel() for t in all_token_seqs)
        token_ids = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)
        modality_ids = torch.full(
            (batch_size, max_len), MODALITY_CONTROL, dtype=torch.long, device=device
        )
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)

        for i in range(batch_size):
            L = all_token_seqs[i].numel()
            token_ids[i, :L] = all_token_seqs[i]
            modality_ids[i, :L] = all_modality_seqs[i]
            attention_mask[i, :L] = 1
            # pad部分用eos id (避免误命中词表), 模态标为control
            token_ids[i, L:] = cfg.control_token_id(cfg.ctrl_eos)

        return EncodedSequence(
            token_ids=token_ids,
            modality_ids=modality_ids,
            attention_mask=attention_mask,
            image_specs=image_specs_per_sample,
            audio_specs=audio_specs_per_sample,
            codec_losses={
                "image_vq": None,
                "audio_vq": None,
            },
        )


# ===== 便捷构造函数 =====
def text_segment(tokens: torch.Tensor) -> ModalitySegment:
    """构造文本片段"""
    if tokens.dim() == 0:
        tokens = tokens.unsqueeze(0)
    return ModalitySegment(modality=MODALITY_TEXT, content=tokens)


def image_segment(image: torch.Tensor, size: Optional[Tuple[int, int]] = None) -> ModalitySegment:
    """构造图像片段 [C,H,W]"""
    return ModalitySegment(
        modality=MODALITY_IMAGE,
        content=image,
        image_size=size or (image.shape[-2], image.shape[-1]),
    )


def audio_segment(audio: torch.Tensor, length: Optional[int] = None) -> ModalitySegment:
    """构造音频片段 [T]"""
    return ModalitySegment(
        modality=MODALITY_AUDIO, content=audio, audio_len=length or audio.shape[-1]
    )


if __name__ == "__main__":
    from multimodal_config import get_multimodal_config

    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    enc = MultimodalEncoder(cfg, codecs=None)

    batch = [
        [
            text_segment(torch.tensor([1, 2, 3, 4, 5])),
            image_segment(torch.randn(3, 64, 64)),
            text_segment(torch.tensor([6, 7])),
        ],
        [
            text_segment(torch.tensor([10, 20])),
            audio_segment(torch.randn(16000)),
        ],
    ]

    out = enc.encode_batch(batch)
    print(f"token_ids: {out.token_ids.shape}")
    print(f"modality_ids: {out.modality_ids.shape}")
    print(f"attention_mask sum: {out.attention_mask.sum(-1)}")
    print(f"sample0 image_specs: {out.image_specs[0]}")
    print(f"sample1 audio_specs: {out.audio_specs[1]}")

    # 验证模态标签
    cfg = enc.cfg
    for i in range(out.token_ids.shape[0]):
        for j in range(out.attention_mask[i].sum().item()):
            tid = out.token_ids[i, j].item()
            mid = out.modality_ids[i, j].item()
            expected = cfg.modality_of_token(tid)
            assert mid == expected, f"sample{i} pos{j}: modality mismatch {mid}!={expected}"
    print("\nModality labels consistent with token ids!")
