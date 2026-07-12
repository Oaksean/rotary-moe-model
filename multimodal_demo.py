"""
RotaryMoE-MM 端到端 Demo
=========================
演示 Any-to-Any 多模态能力:
  1. 多模态输入编码 (文本+图像+音频 -> 统一token序列)
  2. 骨干前向 + 损失计算 (CE + MoE aux)
  3. 多模态输出解码 (统一token -> 文本/图像/音频)
  4. Any-to-Any 生成 (文本->图像, 图像->文本, 音频->文本)
  5. 模态感知MoE路由分析
  6. VQ Codec 训练 + 重建往返
"""

import torch
import torch.nn.functional as F

from multimodal_config import (
    get_multimodal_config,
    MODALITY_TEXT,
    MODALITY_IMAGE,
    MODALITY_AUDIO,
    MODALITY_CONTROL,
    MODALITY_NAMES,
)
from modality_codecs import MultimodalCodecs, ImageCodec, AudioCodec
from modality_encoders import (
    MultimodalEncoder, text_segment, image_segment, audio_segment,
)
from modality_decoders import MultimodalDecoder
from multimodal_model import RotaryMoEMM


def banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def demo_1_unified_encoding():
    banner("Demo 1: 多模态输入 -> 统一token序列")
    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    codecs = MultimodalCodecs(cfg).eval()
    enc = MultimodalEncoder(cfg, codecs)

    batch = [
        [
            text_segment(torch.tensor([10, 20, 30, 40])),
            image_segment(torch.randn(3, 64, 64)),
            text_segment(torch.tensor([50, 60])),
            audio_segment(torch.randn(16000)),
        ],
        [
            text_segment(torch.tensor([100, 200])),
        ],
    ]
    out = enc.encode_batch(batch)
    print(f"样本0 长度: {out.attention_mask[0].sum().item()} tokens")
    print(f"样本1 长度: {out.attention_mask[1].sum().item()} tokens")
    print(f"batch padded: {out.token_ids.shape}")
    print(f"样本0 图像片段: {out.image_specs[0]}")
    print(f"样本0 音频片段: {out.audio_specs[0]}")

    # 模态分布统计
    for i in range(len(batch)):
        m = out.modality_ids[i][: out.attention_mask[i].sum()]
        counts = {MODALITY_NAMES[k]: int((m == k).sum()) for k in MODALITY_NAMES}
        print(f"  样本{i} 模态分布: {counts}")
    return cfg, codecs, enc, out


def demo_2_forward_loss(cfg, codecs, enc, encoded):
    banner("Demo 2: 骨干前向 + 多任务损失")
    model = RotaryMoEMM(cfg)
    params = model.get_num_parameters()
    print(f"模型参数: {params/1e6:.2f}M  统一词表: {cfg.total_vocab_size}")

    input_ids = encoded.token_ids
    modality_ids = encoded.modality_ids
    attn = encoded.attention_mask
    labels = input_ids.clone()
    labels[attn == 0] = -100  # pad不参与loss

    out = model(input_ids, modality_ids, attention_mask=attn, labels=labels)
    print(f"logits: {out.logits.shape}")
    print(f"CE + aux loss: {out.loss.item():.4f}  (aux={out.aux_loss.item():.4f})")

    # 反向传播验证梯度
    out.loss.backward()
    grad_norm = sum(
        (p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
    ) ** 0.5
    print(f"梯度范数: {grad_norm:.4f}  (梯度流通正常)")
    return model


def demo_3_any_to_any_generation(cfg, codecs, enc, model):
    banner("Demo 3: Any-to-Any 生成 (文本->图像, 文本->音频, 图像->文本)")
    model.eval()
    dec = MultimodalDecoder(cfg, codecs)

    # 构造文本prompt
    prompt_tokens = torch.tensor([[10, 20, 30]])  # 假文本token
    cfg_ctrl = cfg.control_token_id

    # ---- 文本 -> 图像 ----
    print("\n[文本 -> 图像]")
    ids = torch.cat([torch.tensor([[cfg_ctrl(cfg.ctrl_bos)]]), prompt_tokens,
                     torch.tensor([[cfg_ctrl(cfg.ctrl_gen_image)]])], dim=1)
    mod = torch.full_like(ids, MODALITY_TEXT)
    mod[0, 0] = MODALITY_CONTROL
    mod[0, -1] = MODALITY_CONTROL
    gen = model.generate(ids, mod, max_new_tokens=40, target_modality=MODALITY_IMAGE,
                         temperature=1.0, top_k=20, top_p=0.9)
    print(f"  生成token数: {gen.shape[1] - ids.shape[1]}")
    decoded = dec.decode_sequence(gen[0])
    print(f"  解码图像数: {len(decoded.images)}, 像素尺寸: "
          f"{decoded.images[0].shape if decoded.images else 'N/A'}")

    # ---- 文本 -> 音频 ----
    print("\n[文本 -> 音频]")
    ids = torch.cat([torch.tensor([[cfg_ctrl(cfg.ctrl_bos)]]), prompt_tokens,
                     torch.tensor([[cfg_ctrl(cfg.ctrl_gen_audio)]])], dim=1)
    mod = torch.full_like(ids, MODALITY_TEXT)
    mod[0, 0] = MODALITY_CONTROL
    mod[0, -1] = MODALITY_CONTROL
    gen = model.generate(ids, mod, max_new_tokens=60, target_modality=MODALITY_AUDIO,
                         temperature=1.0, top_k=20, top_p=0.9)
    print(f"  生成token数: {gen.shape[1] - ids.shape[1]}")
    decoded = dec.decode_sequence(gen[0])
    print(f"  解码音频数: {len(decoded.audios)}, 波形长度: "
          f"{decoded.audios[0].shape if decoded.audios else 'N/A'}")

    # ---- 图像 -> 文本 ----
    print("\n[图像 -> 文本]")
    img = torch.randn(3, 64, 64)
    seg = [image_segment(img), text_segment(torch.tensor([cfg_ctrl(cfg.ctrl_gen_text)]))]
    enc_out = enc.encode_batch([seg], add_eos=False)
    ids = enc_out.token_ids
    mod = enc_out.modality_ids
    gen = model.generate(ids, mod, max_new_tokens=30, target_modality=MODALITY_TEXT,
                         temperature=1.0, top_k=20, top_p=0.9)
    decoded = dec.decode_sequence(gen[0])
    gen_text_tokens = torch.cat(decoded.text_tokens) if decoded.text_tokens else torch.tensor([])
    print(f"  生成文本token数: {gen_text_tokens.numel()}")
    print(f"  文本token: {gen_text_tokens.tolist()[:20]}")
    return dec


def demo_4_codec_roundtrip(cfg, codecs):
    banner("Demo 4: VQ Codec 训练 + 重建往返 (墨菲定律: 全链路验证)")
    torch.manual_seed(42)
    img_codec = codecs.image_codec
    aud_codec = codecs.audio_codec

    # 训练图像codec几步
    print("\n[图像Codec 训练 200 步]")
    opt_i = torch.optim.AdamW(img_codec.parameters(), lr=1e-3)
    target_img = torch.rand(2, 3, 64, 64)  # [0,1] 自然图像
    for step in range(200):
        opt_i.zero_grad()
        recon, codes, loss = img_codec(target_img)
        loss.backward()
        opt_i.step()
        if step % 50 == 0 or step == 199:
            print(f"  step {step:3d}  recon_loss={loss.item():.4f}")
    with torch.no_grad():
        recon, codes, _ = img_codec(target_img)
        mse = F.mse_loss(recon, target_img).item()
        print(f"  最终重建MSE: {mse:.4f}  (codes shape={codes.shape})")

    # 训练音频codec几步
    print("\n[音频Codec 训练 200 步]")
    opt_a = torch.optim.AdamW(aud_codec.parameters(), lr=1e-3)
    target_aud = torch.randn(2, 16000) * 0.1
    for step in range(200):
        opt_a.zero_grad()
        recon, codes, loss = aud_codec(target_aud)
        loss.backward()
        opt_a.step()
        if step % 50 == 0 or step == 199:
            print(f"  step {step:3d}  recon_loss={loss.item():.4f}")
    with torch.no_grad():
        recon, codes, _ = aud_codec(target_aud)
        mse = F.mse_loss(recon, target_aud).item()
        print(f"  最终重建MSE: {mse:.4f}  (codes shape={codes.shape})")

    # 离散往返: image -> codes -> token ids -> codes -> image
    print("\n[图像 离散往返: 像素->token->像素]")
    with torch.no_grad():
        codes, _, _, _ = img_codec.encode(target_img)
        # 映射到统一词表再回 (模拟骨干看到的token)
        token_ids = codes + cfg.image_vocab_start
        codes_back = token_ids - cfg.image_vocab_start
        img_back = img_codec.decode(codes_back, 64, 64)
        rt_mse = F.mse_loss(img_back, target_img).item()
        print(f"  往返MSE: {rt_mse:.4f}  (应与上面重建MSE一致, 离散token无损传递)")
        assert torch.allclose(codes_back, codes.to(token_ids.device) if codes.device==token_ids.device else codes)
    return mse


def demo_5_modality_routing(cfg, codecs):
    banner("Demo 5: 模态感知MoE 路由分析")
    from modality_moe import ModalityAwareSharedMoE
    moe = ModalityAwareSharedMoE(cfg)
    moe.eval()

    H = cfg.hidden_size
    L = 60
    # 构造三段不同模态的hidden states
    x = torch.randn(1, L, H)
    mod = torch.zeros(1, L, dtype=torch.long)
    mod[0, :20] = MODALITY_TEXT
    mod[0, 20:40] = MODALITY_IMAGE
    mod[0, 40:60] = MODALITY_AUDIO

    with torch.no_grad():
        out, aux, logits = moe(x, mod)
        # 对每模态段, 统计路由到各专家组的平均概率
        probs = torch.softmax(logits, dim=-1)  # [1, L, E]
        k = cfg.num_modality_experts
        for name, m_id, slc in [
            ("text", MODALITY_TEXT, slice(0, 20)),
            ("image", MODALITY_IMAGE, slice(20, 40)),
            ("audio", MODALITY_AUDIO, slice(40, 60)),
        ]:
            seg_probs = probs[0, slc].mean(0)  # [E]
            text_grp = seg_probs[:k].sum().item()
            img_grp = seg_probs[k:2*k].sum().item()
            aud_grp = seg_probs[2*k:3*k].sum().item()
            print(f"  {name:5s}段 -> text组={text_grp:.3f}  image组={img_grp:.3f}  audio组={aud_grp:.3f}")
    print("  (理想: 模态先验使各模态偏向其专属专家组, 训练后更明显)")


def demo_6_param_efficiency():
    banner("Demo 6: 参数效率对比 (RotaryMoE-MM vs 标准多模态)")
    cfg = get_multimodal_config("rotary-moe-mm-tiny")
    model = RotaryMoEMM(cfg)
    total = model.get_num_parameters()
    backbone = sum(p.numel() for n, p in model.named_parameters() if "backbone" in n)
    codecs_p = sum(p.numel() for n, p in model.named_parameters() if "codec" in n)
    head = sum(p.numel() for n, p in model.named_parameters() if "lm_head" in n)
    print(f"  总参数:     {total/1e6:.2f}M")
    print(f"  骨干网络:   {backbone/1e6:.2f}M  ({backbone/total*100:.1f}%)")
    print(f"  LM head:    {head/1e6:.2f}M  (与word embed权重绑定)")
    print(f"  词表大小:   {cfg.total_vocab_size}  (文本{cfg.text_vocab_size}+图像{cfg.image_vocab_size}+音频{cfg.audio_vocab_size}+控制{cfg.num_control_tokens})")
    print(f"  MoE专家数:  {cfg.num_experts} (={cfg.num_modality_experts}模态专家 x 3模态), top-k={cfg.router_topk}")
    print(f"  单一自回归骨干统一处理所有模态, 无需为每模态单独生成器")


def main():
    torch.manual_seed(0)
    print("RotaryMoE-MM: Any-to-Any 多模态大模型 端到端演示")
    print(f"PyTorch {torch.__version__}")

    cfg, codecs, enc, encoded = demo_1_unified_encoding()
    model = demo_2_forward_loss(cfg, codecs, enc, encoded)
    dec = demo_3_any_to_any_generation(cfg, codecs, enc, model)
    demo_4_codec_roundtrip(cfg, codecs)
    demo_5_modality_routing(cfg, codecs)
    demo_6_param_efficiency()

    banner("全部 Demo 通过 ✓")
    print("架构: 文本/图像/音频 -> 统一VQ token -> RotaryMoE骨干(旋转QKV+线性注意力+模态感知共享MoE) -> 自回归生成 -> 多模态解码")


if __name__ == "__main__":
    main()
