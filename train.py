"""
Training Script for RotaryMoE
训练脚本
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Optional, Dict, Any
from tqdm import tqdm
import json
from datetime import datetime

from config import RotaryMoEConfig, get_config
from model import RotaryMoEForCausalLM


class TextDataset(Dataset):
    """
    文本数据集
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int = 512,
        vocab_size: int = 32000,
    ):
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # 加载数据 (这里用随机数据作为示例)
        # 实际使用时应该加载真实数据
        self.data = torch.randint(0, vocab_size, (10000, seq_len))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "input_ids": self.data[idx],
            "labels": self.data[idx],
        }


class Trainer:
    """
    训练器
    """

    def __init__(
        self,
        model: RotaryMoEForCausalLM,
        config: RotaryMoEConfig,
        train_config: Dict[str, Any],
    ):
        self.model = model
        self.config = config
        self.train_config = train_config

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=train_config.get("learning_rate", 1e-4),
            weight_decay=train_config.get("weight_decay", 0.01),
            betas=(0.9, 0.95),
        )

        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=train_config.get("num_epochs", 10),
            eta_min=train_config.get("min_lr", 1e-6),
        )

        # 梯度累积
        self.gradient_accumulation_steps = train_config.get(
            "gradient_accumulation_steps", 1
        )

        # 混合精度
        self.use_amp = train_config.get("use_amp", True) and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # 日志
        self.log_dir = train_config.get("log_dir", "./logs")
        os.makedirs(self.log_dir, exist_ok=True)

        # 检查点
        self.checkpoint_dir = train_config.get("checkpoint_dir", "./checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.global_step = 0
        self.best_loss = float("inf")

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """
        训练一个epoch

        Args:
            dataloader: 数据加载器
            epoch: 当前epoch

        Returns:
            训练指标
        """
        self.model.train()
        total_loss = 0.0
        total_lm_loss = 0.0
        total_lb_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(progress_bar):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            # 混合精度
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(input_ids, labels=labels)
                loss = outputs.loss

            # 梯度累积
            loss = loss / self.gradient_accumulation_steps

            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # 更新参数
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.train_config.get("max_grad_norm", 1.0),
                )

                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

            # 记录损失
            total_loss += loss.item() * self.gradient_accumulation_steps
            if (
                hasattr(outputs, "load_balance_loss")
                and outputs.load_balance_loss is not None
            ):
                total_lb_loss += outputs.load_balance_loss.item()
            num_batches += 1

            # 更新进度条
            progress_bar.set_postfix(
                {
                    "loss": f"{loss.item() * self.gradient_accumulation_steps:.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                }
            )

        # 更新学习率
        self.scheduler.step()

        return {
            "loss": total_loss / num_batches,
            "lm_loss": total_lm_loss / num_batches,
            "lb_loss": total_lb_loss / num_batches,
        }

    def evaluate(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, float]:
        """
        评估模型

        Args:
            dataloader: 数据加载器

        Returns:
            评估指标
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(input_ids, labels=labels)
                total_loss += outputs.loss.item()
                num_batches += 1

        return {
            "eval_loss": total_loss / num_batches,
            "perplexity": math.exp(total_loss / num_batches),
        }

    def save_checkpoint(
        self,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
    ):
        """
        保存检查点

        Args:
            epoch: 当前epoch
            metrics: 指标
            is_best: 是否是最佳模型
        """
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config.__dict__,
        }

        # 保存最新检查点
        checkpoint_path = os.path.join(self.checkpoint_dir, "checkpoint_latest.pt")
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "checkpoint_best.pt")
            torch.save(checkpoint, best_path)
            print(f"Saved best model with loss: {metrics['loss']:.4f}")

        # 定期保存
        if epoch % 5 == 0:
            epoch_path = os.path.join(
                self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"
            )
            torch.save(checkpoint, epoch_path)

    def train(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 10,
    ):
        """
        完整训练流程

        Args:
            train_dataloader: 训练数据加载器
            eval_dataloader: 评估数据加载器
            num_epochs: 训练轮数
        """
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {self.model.get_num_parameters() / 1e9:.2f}B")

        for epoch in range(1, num_epochs + 1):
            print(f"\n{'=' * 50}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'=' * 50}")

            # 训练
            train_metrics = self.train_epoch(train_dataloader, epoch)
            print(f"Train loss: {train_metrics['loss']:.4f}")

            # 评估
            if eval_dataloader is not None:
                eval_metrics = self.evaluate(eval_dataloader)
                print(f"Eval loss: {eval_metrics['eval_loss']:.4f}")
                print(f"Perplexity: {eval_metrics['perplexity']:.2f}")

            # 保存检查点
            is_best = train_metrics["loss"] < self.best_loss
            if is_best:
                self.best_loss = train_metrics["loss"]

            self.save_checkpoint(epoch, train_metrics, is_best)

        print("\nTraining completed!")


def main():
    """主函数"""
    # 训练配置
    train_config = {
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "num_epochs": 10,
        "min_lr": 1e-6,
        "gradient_accumulation_steps": 4,
        "max_grad_norm": 1.0,
        "use_amp": True,
        "log_dir": "./logs",
        "checkpoint_dir": "./checkpoints",
    }

    # 模型配置
    config = get_config("rotary-moe-3b")

    # 创建模型
    print("Creating model...")
    model = RotaryMoEForCausalLM(config)

    # 创建数据集
    print("Creating datasets...")
    train_dataset = TextDataset("train.txt", seq_len=512)
    eval_dataset = TextDataset("eval.txt", seq_len=512)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    # 创建训练器
    trainer = Trainer(model, config, train_config)

    # 开始训练
    trainer.train(
        train_dataloader,
        eval_dataloader,
        num_epochs=train_config["num_epochs"],
    )


if __name__ == "__main__":
    main()
