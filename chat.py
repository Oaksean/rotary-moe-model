"""
Interactive Chat with RotaryMoE
交互式对话测试
"""

import torch
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import RotaryMoEConfig
from model import RotaryMoEForCausalLM


class ChatSession:
    """对话会话"""

    def __init__(
        self,
        model: RotaryMoEForCausalLM,
        max_context_length: int = 512,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
    ):
        self.model = model
        self.max_context_length = max_context_length
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        self.context = []
        self.device = next(model.parameters()).device

    def encode(self, text: str) -> torch.Tensor:
        """简单编码（字符级）"""
        # 简单的字符级编码
        tokens = [ord(c) % self.model.config.vocab_size for c in text]
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def decode(self, tokens: torch.Tensor) -> str:
        """简单解码（字符级）"""
        # 简单的字符级解码
        chars = [chr(t.item() % 128 + 32) for t in tokens[0]]
        return "".join(chars)

    def generate_response(self, user_input: str, max_new_tokens: int = 100) -> str:
        """生成回复"""
        # 编码输入
        input_ids = self.encode(user_input)

        # 生成
        self.model.eval()
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
            )

        # 解码输出
        response = self.decode(output_ids)

        # 只返回新生成的部分
        new_tokens = output_ids.shape[1] - input_ids.shape[1]
        return response[-new_tokens:] if new_tokens > 0 else response

    def chat(self):
        """交互式对话"""
        print("\n" + "=" * 60)
        print("RotaryMoE 对话测试")
        print("=" * 60)
        print(f"模型参数: {self.model.get_num_parameters() / 1e6:.1f}M")
        print(f"设备: {self.device}")
        print(f"温度: {self.temperature}, Top-K: {self.top_k}, Top-P: {self.top_p}")
        print("-" * 60)
        print("输入 'quit' 或 'exit' 退出")
        print("输入 'clear' 清空上下文")
        print("输入 'info' 查看模型信息")
        print("=" * 60 + "\n")

        while True:
            try:
                user_input = input("用户: ").strip()

                if not user_input:
                    continue

                # 命令处理
                if user_input.lower() in ["quit", "exit"]:
                    print("\n再见！")
                    break

                if user_input.lower() == "clear":
                    self.context = []
                    print("上下文已清空\n")
                    continue

                if user_input.lower() == "info":
                    self.print_model_info()
                    continue

                # 生成回复
                print("模型: ", end="", flush=True)
                response = self.generate_response(user_input)
                print(response)
                print()

            except KeyboardInterrupt:
                print("\n\n对话中断，再见！")
                break
            except Exception as e:
                print(f"\n错误: {e}")
                continue

    def print_model_info(self):
        """打印模型信息"""
        print("\n" + "-" * 60)
        print("模型信息:")
        print(f"  总参数: {self.model.get_num_parameters() / 1e6:.1f}M")
        print(f"  激活参数: {self.model.config.active_params_estimate / 1e6:.1f}M")
        print(f"  层数: {self.model.config.num_hidden_layers}")
        print(f"  隐藏层大小: {self.model.config.hidden_size}")
        print(f"  注意力头数: {self.model.config.num_attention_heads}")
        print(f"  专家数: {self.model.config.num_experts}")
        print(f"  词汇表大小: {self.model.config.vocab_size}")
        print(f"  最大序列长度: {self.model.config.max_position_embeddings}")
        print("-" * 60 + "\n")


def create_small_model():
    """创建小规模测试模型"""
    config = RotaryMoEConfig(
        vocab_size=10000,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        head_dim=64,
        intermediate_size=512,
        num_experts=4,
        expert_intermediate_size=128,
        shared_expert_intermediate_size=64,
        max_position_embeddings=512,
        use_rotary_qkv=True,
        use_linear_attention=True,
        use_moe=True,
        use_dynamic_depth=False,  # 简化测试
    )

    return RotaryMoEForCausalLM(config)


def main():
    """主函数"""
    print("=" * 60)
    print("RotaryMoE 对话测试系统")
    print("=" * 60)

    # 检测设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    # 创建模型
    print("\n正在创建模型...")
    model = create_small_model()
    model.to(device)

    print(f"模型创建完成！")
    print(f"总参数: {model.get_num_parameters() / 1e6:.1f}M")

    # 内存估算
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        param_memory = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"模型内存: {param_memory / (1024**2):.2f} MB")

    # 创建对话会话
    session = ChatSession(
        model,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
    )

    # 开始对话
    session.chat()


if __name__ == "__main__":
    main()
