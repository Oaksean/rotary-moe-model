"""
Interactive Chat with RotaryMoE
交互式对话测试 - 支持中文
"""

import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import RotaryMoEConfig
from model import RotaryMoEForCausalLM


class SimpleTokenizer:
    """简单的字符级分词器"""

    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.pad_token = 0
        self.unk_token = 1
        self.bos_token = 2
        self.eos_token = 3

    def encode(self, text: str) -> list:
        """编码文本为token IDs"""
        tokens = []
        for char in text:
            # 使用Unicode编码，映射到词汇表范围
            token_id = ord(char) % (self.vocab_size - 4) + 4
            tokens.append(token_id)
        return tokens

    def decode(self, token_ids: list) -> str:
        """解码token IDs为文本"""
        chars = []
        for token_id in token_ids:
            if token_id < 4:  # 特殊token
                continue
            # 反向映射回字符
            char_code = (token_id - 4) % 65536
            try:
                chars.append(chr(char_code))
            except:
                chars.append("?")
        return "".join(chars)


class ChatBot:
    """对话机器人"""

    def __init__(self, model_size: str = "small"):
        print("=" * 60)
        print("RotaryMoE 对话系统")
        print("=" * 60)

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"设备: {self.device}")

        # 创建模型
        print("\n正在加载模型...")
        self.model = self._create_model(model_size)
        self.model.to(self.device)
        self.model.eval()

        params = self.model.get_num_parameters()
        print(f"模型参数: {params:,} ({params / 1e6:.1f}M)")

        # 分词器
        self.tokenizer = SimpleTokenizer(self.model.config.vocab_size)

        # 对话历史
        self.history = []

        print("\n模型加载完成！")
        print("-" * 60)

    def _create_model(self, size: str) -> RotaryMoEForCausalLM:
        """创建模型"""
        if size == "small":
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
                use_dynamic_depth=False,
            )
        else:
            config = RotaryMoEConfig(
                vocab_size=32000,
                hidden_size=512,
                num_hidden_layers=8,
                num_attention_heads=8,
                head_dim=64,
                intermediate_size=1024,
                num_experts=8,
                expert_intermediate_size=256,
                shared_expert_intermediate_size=128,
                max_position_embeddings=1024,
                use_rotary_qkv=True,
                use_linear_attention=True,
                use_moe=True,
                use_dynamic_depth=False,
            )

        return RotaryMoEForCausalLM(config)

    def generate(
        self,
        input_text: str,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> str:
        """生成回复"""
        # 编码
        input_ids = self.tokenizer.encode(input_text)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        # 生成
        with torch.no_grad():
            output_tensor = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )

        # 解码
        output_ids = output_tensor[0].tolist()
        new_tokens = output_ids[len(input_ids) :]

        return self.tokenizer.decode(new_tokens)

    def chat_loop(self):
        """对话循环"""
        print("\n" + "=" * 60)
        print("开始对话 (输入 'quit' 退出, 'clear' 清空历史)")
        print("=" * 60 + "\n")

        while True:
            try:
                # 获取用户输入
                user_input = input("你: ").strip()

                if not user_input:
                    continue

                # 命令处理
                if user_input.lower() in ["quit", "exit", "q"]:
                    print("\n再见！")
                    break

                if user_input.lower() == "clear":
                    self.history = []
                    print("对话历史已清空\n")
                    continue

                if user_input.lower() == "info":
                    self._print_info()
                    continue

                # 生成回复
                print("RotaryMoE: ", end="", flush=True)

                # 构建上下文
                context = " ".join(self.history[-3:]) + " " + user_input
                context = context.strip()

                # 生成
                response = self.generate(
                    context,
                    max_new_tokens=50,
                    temperature=0.8,
                )

                print(response)
                print()

                # 更新历史
                self.history.append(user_input)
                self.history.append(response)

            except KeyboardInterrupt:
                print("\n\n对话中断，再见！")
                break
            except Exception as e:
                print(f"\n错误: {e}")
                import traceback

                traceback.print_exc()
                continue

    def _print_info(self):
        """打印模型信息"""
        print("\n" + "-" * 60)
        print("模型信息:")
        print(f"  参数量: {self.model.get_num_parameters():,}")
        print(f"  层数: {self.model.config.num_hidden_layers}")
        print(f"  隐藏层: {self.model.config.hidden_size}")
        print(f"  注意力头: {self.model.config.num_attention_heads}")
        print(f"  专家数: {self.model.config.num_experts}")
        print(f"  词汇表: {self.model.config.vocab_size}")
        print(f"  设备: {self.device}")
        print("-" * 60 + "\n")


def demo_generation():
    """演示生成功能"""
    print("=" * 60)
    print("RotaryMoE 生成演示")
    print("=" * 60)

    # 创建模型
    print("\n加载模型...")
    bot = ChatBot("small")

    # 测试生成
    test_prompts = [
        "你好",
        "今天天气",
        "人工智能",
        "深度学习",
    ]

    print("\n" + "-" * 60)
    print("生成测试:")
    print("-" * 60 + "\n")

    for prompt in test_prompts:
        print(f"输入: {prompt}")
        response = bot.generate(prompt, max_new_tokens=30)
        print(f"输出: {response}")
        print()

    print("=" * 60)
    print("演示完成！")
    print("=" * 60)


def interactive_chat():
    """交互式对话"""
    bot = ChatBot("small")
    bot.chat_loop()


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="RotaryMoE 对话系统")
    parser.add_argument("--demo", action="store_true", help="运行演示模式")
    parser.add_argument("--chat", action="store_true", help="运行交互式对话")

    args = parser.parse_args()

    if args.demo:
        demo_generation()
    elif args.chat:
        interactive_chat()
    else:
        # 默认运行演示
        print("运行演示模式 (使用 --chat 启动交互式对话)\n")
        demo_generation()

        print("\n是否进入交互式对话? (y/n): ", end="")
        choice = input().strip().lower()
        if choice == "y":
            interactive_chat()


if __name__ == "__main__":
    main()
