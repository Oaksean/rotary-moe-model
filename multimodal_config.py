"""
RotaryMoE-MM 多模态配置
Any-to-Any 统一离散 token 架构配置
"""

from dataclasses import dataclass, field
from typing import List, Optional

from config import RotaryMoEConfig


# 模态标识
MODALITY_TEXT = 0
MODALITY_IMAGE = 1
MODALITY_AUDIO = 2
MODALITY_CONTROL = 3  # 控制token（边界/生成指令）

MODALITY_NAMES = {
    MODALITY_TEXT: "text",
    MODALITY_IMAGE: "image",
    MODALITY_AUDIO: "audio",
    MODALITY_CONTROL: "control",
}


@dataclass
class MultimodalConfig(RotaryMoEConfig):
    """RotaryMoE-MM 多模态配置，继承文本配置并扩展模态参数"""

    # ===== 统一词表布局 =====
    # 文本词表: [0, text_vocab_size)
    # 图像VQ词表: [text_vocab_size, text_vocab_size + image_vocab_size)
    # 音频VQ词表: [text_vocab_size + image_vocab_size, ...)
    # 控制token: [..., total_vocab_size)
    text_vocab_size: int = 32000
    image_vocab_size: int = 8192   # 图像 VQ codebook 大小
    audio_vocab_size: int = 4096   # 音频 VQ codebook 大小
    num_control_tokens: int = 16   # 控制token数量

    # 覆盖父类 vocab_size 的语义：这里表示统一词表总大小
    # 通过 __post_init__ 自动计算

    # ===== 图像 codec 参数 =====
    image_channels: int = 3
    image_patch_size: int = 16      # VQ patch 大小 (16x16)
    image_hidden_size: int = 256    # 图像编码器隐藏维度
    image_num_layers: int = 4
    image_codebook_dim: int = 256
    image_max_tokens: int = 256     # 单张图像最大token数

    # ===== 音频 codec 参数 =====
    audio_sample_rate: int = 16000
    audio_frame_ms: float = 10.0    # 每帧 10ms
    audio_hidden_size: int = 128
    audio_num_layers: int = 4
    audio_codebook_dim: int = 128
    audio_max_tokens: int = 512

    # ===== 模态感知 MoE 参数 =====
    use_modality_moe: bool = True
    num_modality_experts: int = 4   # 每模态专家数
    modality_embedding_dim: int = 16  # 模态标识embedding维度
    modality_route_weight: float = 0.3  # 模态先验对路由的影响权重

    # ===== 控制token定义 (相对控制段起始的偏移) =====
    # 真实id = text_vocab_size + image_vocab_size + audio_vocab_size + offset
    ctrl_bos: int = 0       # 序列起始
    ctrl_img_start: int = 1  # <img>
    ctrl_img_end: int = 2    # </img>
    ctrl_aud_start: int = 3  # <aud>
    ctrl_aud_end: int = 4    # </aud>
    ctrl_gen_text: int = 5   # 指令: 生成文本
    ctrl_gen_image: int = 6  # 指令: 生成图像
    ctrl_gen_audio: int = 7  # 指令: 生成音频
    ctrl_eos: int = 8        # 序列终止

    # 是否在MoE中为每层注入模态embedding
    inject_modality_embedding: bool = True

    def __post_init__(self):
        # 计算统一词表大小
        self.vocab_size = (
            self.text_vocab_size
            + self.image_vocab_size
            + self.audio_vocab_size
            + self.num_control_tokens
        )
        super().__post_init__()

    # ===== 词表分区索引工具 =====
    @property
    def image_vocab_start(self) -> int:
        return self.text_vocab_size

    @property
    def audio_vocab_start(self) -> int:
        return self.text_vocab_size + self.image_vocab_size

    @property
    def control_vocab_start(self) -> int:
        return self.text_vocab_size + self.image_vocab_size + self.audio_vocab_size

    @property
    def total_vocab_size(self) -> int:
        return self.vocab_size

    def control_token_id(self, offset: int) -> int:
        return self.control_vocab_start + offset

    def modality_of_token(self, token_id: int) -> int:
        """根据token id判断所属模态"""
        if token_id < self.text_vocab_size:
            return MODALITY_TEXT
        elif token_id < self.audio_vocab_start:
            return MODALITY_IMAGE
        elif token_id < self.control_vocab_start:
            return MODALITY_AUDIO
        else:
            return MODALITY_CONTROL

    def is_text_token(self, token_id: int) -> bool:
        return token_id < self.text_vocab_size

    def is_image_token(self, token_id: int) -> bool:
        return self.image_vocab_start <= token_id < self.audio_vocab_start

    def is_audio_token(self, token_id: int) -> bool:
        return self.audio_vocab_start <= token_id < self.control_vocab_start

    def is_control_token(self, token_id: int) -> bool:
        return token_id >= self.control_vocab_start

    def image_token_to_code(self, token_id: int) -> int:
        return token_id - self.image_vocab_start

    def audio_token_to_code(self, token_id: int) -> int:
        return token_id - self.audio_vocab_start

    def code_to_image_token(self, code: int) -> int:
        return self.image_vocab_start + code

    def code_to_audio_token(self, code: int) -> int:
        return self.audio_vocab_start + code


# ===== 预定义多模态配置 =====
MULTIMODAL_CONFIGS = {
    "rotary-moe-mm-tiny": MultimodalConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        head_dim=32,
        intermediate_size=512,
        num_modality_experts=2,
        num_experts=6,   # = num_modality_experts * 3 (text/image/audio)
        router_topk=2,
        expert_intermediate_size=128,
        shared_expert_intermediate_size=128,
        text_vocab_size=1000,
        image_vocab_size=512,
        audio_vocab_size=256,
        num_control_tokens=16,
        max_position_embeddings=2048,
        use_dynamic_depth=False,
        image_hidden_size=64,
        audio_hidden_size=64,
        image_num_layers=2,
        audio_num_layers=2,
        image_max_tokens=64,
        audio_max_tokens=128,
    ),
    "rotary-moe-mm-small": MultimodalConfig(
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        head_dim=64,
        intermediate_size=1024,
        num_modality_experts=4,
        num_experts=12,  # = num_modality_experts * 3
        router_topk=2,
        expert_intermediate_size=256,
        shared_expert_intermediate_size=256,
        text_vocab_size=8000,
        image_vocab_size=2048,
        audio_vocab_size=1024,
    ),
    "rotary-moe-mm-base": MultimodalConfig(
        hidden_size=1024,
        num_hidden_layers=16,
        num_attention_heads=16,
        head_dim=64,
        intermediate_size=2816,
        num_modality_experts=4,
        num_experts=12,  # = num_modality_experts * 3
        router_topk=2,
        expert_intermediate_size=512,
        shared_expert_intermediate_size=512,
        text_vocab_size=32000,
        image_vocab_size=8192,
        audio_vocab_size=4096,
    ),
}


def get_multimodal_config(name: str = "rotary-moe-mm-small") -> MultimodalConfig:
    if name in MULTIMODAL_CONFIGS:
        return MULTIMODAL_CONFIGS[name]
    raise ValueError(
        f"Unknown multimodal config: {name}. Available: {list(MULTIMODAL_CONFIGS.keys())}"
    )


if __name__ == "__main__":
    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    print(f"Total unified vocab: {cfg.total_vocab_size}")
    print(f"  text  : [0, {cfg.text_vocab_size})")
    print(f"  image : [{cfg.image_vocab_start}, {cfg.audio_vocab_start})")
    print(f"  audio : [{cfg.audio_vocab_start}, {cfg.control_vocab_start})")
    print(f"  ctrl  : [{cfg.control_vocab_start}, {cfg.total_vocab_size})")
    print(f"<img> id = {cfg.control_token_id(cfg.ctrl_img_start)}")
    print(f"Total params est: {cfg.total_params_estimate / 1e6:.2f}M")
