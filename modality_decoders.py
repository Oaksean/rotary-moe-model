"""
多模态输出解码器
将模型生成的统一token id序列 切分并解码为各模态原始信号

依赖控制token (<img>/</img>, <aud>/</aud>) 定位模态片段边界
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from multimodal_config import (
    MultimodalConfig,
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_CONTROL,
)
from modality_encoders import EncodedSequence


@dataclass
class DecodedOutput:
    """解码后的多模态输出(每个样本一个)"""
    text_tokens: List[torch.Tensor]           # 文本片段列表(每段一个tensor)
    images: List[torch.Tensor]                # 解码图像列表 [C,H,W]
    image_token_chunks: List[torch.Tensor]    # 原始图像token(供调试)
    audios: List[torch.Tensor]                # 解码音频列表 [T]
    audio_token_chunks: List[torch.Tensor]
    raw_token_ids: torch.Tensor               # 原始token序列


class MultimodalDecoder:
    """多模态输出解码器 (无参数, 依赖codecs做反量化)"""

    def __init__(self, cfg: MultimodalConfig, codecs=None):
        self.cfg = cfg
        self.codecs = codecs

    def decode_sequence(
        self,
        token_ids: torch.Tensor,
        audio_default_len: int = 16000,
        image_default_size: Tuple[int, int] = (64, 64),
    ) -> DecodedOutput:
        """解码单个样本的token序列 [L] -> DecodedOutput"""
        cfg = self.cfg
        device = token_ids.device
        ids = token_ids.tolist()

        text_tokens = []
        images = []
        image_chunks = []
        audios = []
        audio_chunks = []

        i = 0
        text_buf = []
        L = len(ids)

        def flush_text():
            nonlocal text_buf
            if text_buf:
                text_tokens.append(torch.tensor(text_buf, dtype=torch.long, device=device))
                text_buf = []

        while i < L:
            tid = ids[i]

            if tid == cfg.control_token_id(cfg.ctrl_img_start):
                flush_text()
                # 收集图像token直到 </img>
                img_ids = []
                i += 1
                while i < L and ids[i] != cfg.control_token_id(cfg.ctrl_img_end):
                    if cfg.is_image_token(ids[i]):
                        img_ids.append(cfg.image_token_to_code(ids[i]))
                    i += 1
                if img_ids:
                    codes = torch.tensor(img_ids, dtype=torch.long, device=device)
                    image_chunks.append(codes)
                    if self.codecs is not None:
                        # 推断H,W: 由token数反推 (默认方形)
                        n = codes.numel()
                        p = cfg.image_patch_size
                        side = int(round((n ** 0.5)))
                        if side * side != n:
                            side = image_default_size[0] // p
                        H = W = side * p
                        img = self.codecs.decode_image(codes.unsqueeze(0), H, W).squeeze(0)
                        images.append(img)
                i += 1  # 跳过 </img>
                continue

            if tid == cfg.control_token_id(cfg.ctrl_aud_start):
                flush_text()
                aud_ids = []
                i += 1
                while i < L and ids[i] != cfg.control_token_id(cfg.ctrl_aud_end):
                    if cfg.is_audio_token(ids[i]):
                        aud_ids.append(cfg.audio_token_to_code(ids[i]))
                    i += 1
                if aud_ids:
                    codes = torch.tensor(aud_ids, dtype=torch.long, device=device)
                    audio_chunks.append(codes)
                    if self.codecs is not None:
                        # 推断目标长度: 由帧数反推
                        frame_len = int(cfg.audio_sample_rate * cfg.audio_frame_ms / 1000)
                        hop = frame_len // 2
                        T = (codes.numel() - 1) * hop + frame_len
                        T = max(T, audio_default_len)
                        aud = self.codecs.decode_audio(codes.unsqueeze(0), T).squeeze(0)
                        audios.append(aud)
                i += 1
                continue

            # 控制token (bos/eos/gen_xxx) 跳过
            if cfg.is_control_token(tid):
                if tid == cfg.control_token_id(cfg.ctrl_eos):
                    break
                i += 1
                continue

            # 文本token
            text_buf.append(tid)
            i += 1

        flush_text()

        return DecodedOutput(
            text_tokens=text_tokens,
            images=images,
            image_token_chunks=image_chunks,
            audios=audios,
            audio_token_chunks=audio_chunks,
            raw_token_ids=token_ids,
        )

    def decode_batch(
        self,
        token_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        audio_default_len: int = 16000,
        image_default_size: Tuple[int, int] = (64, 64),
    ) -> List[DecodedOutput]:
        """解码batch [B, L] -> List[DecodedOutput]"""
        results = []
        B = token_ids.shape[0]
        for b in range(B):
            if attention_mask is not None:
                L = int(attention_mask[b].sum().item())
                seq = token_ids[b, :L]
            else:
                seq = token_ids[b]
            results.append(
                self.decode_sequence(seq, audio_default_len, image_default_size)
            )
        return results


if __name__ == "__main__":
    from multimodal_config import get_multimodal_config
    from modality_encoders import (
        MultimodalEncoder, text_segment, image_segment, audio_segment,
    )

    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    enc = MultimodalEncoder(cfg, codecs=None)
    dec = MultimodalDecoder(cfg, codecs=None)

    batch = [
        [
            text_segment(torch.tensor([1, 2, 3])),
            image_segment(torch.randn(3, 64, 64)),
            text_segment(torch.tensor([4, 5])),
            audio_segment(torch.randn(16000)),
        ]
    ]
    out = enc.encode_batch(batch)
    print(f"encoded tokens: {out.token_ids.shape}")

    decoded = dec.decode_batch(out.token_ids, out.attention_mask)
    d0 = decoded[0]
    print(f"text segments: {len(d0.text_tokens)} -> {[t.tolist() for t in d0.text_tokens]}")
    print(f"image chunks: {[c.numel() for c in d0.image_token_chunks]}")
    print(f"audio chunks: {[c.numel() for c in d0.audio_token_chunks]}")

    # 验证文本往返
    assert d0.text_tokens[0].tolist() == [1, 2, 3]
    assert d0.text_tokens[1].tolist() == [4, 5]
    print("\nRound-trip text preserved!")
