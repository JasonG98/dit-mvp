from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dit_mvp.diffusion.diffusion import DiffusionProcess


class EMA:
    """指数移动平均."""

    def __init__(self, beta: float):
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model: nn.Module, current_model: nn.Module) -> None:
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters(), strict=False):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(
        self,
        ema_model: nn.Module,
        model: nn.Module,
        step_start_ema: int = 2000,
    ) -> None:
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
        else:
            self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model: nn.Module, model: nn.Module) -> None:
        ema_model.load_state_dict(model.state_dict())


class DiffusionTrainer:
    """扩散模型训练器."""

    def __init__(
        self,
        model: nn.Module,
        diffusion: DiffusionProcess,
        dataloader: DataLoader,
        config: dict[str, Any],
        device: torch.device,
    ):
        self.model = model.to(device)
        self.diffusion = diffusion
        self.dataloader = dataloader
        self.config = config
        self.device = device

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )

        # EMA
        self.use_ema = config["training"].get("use_ema", False)
        self.ema_model: nn.Module | None = None
        self.ema_helper: EMA | None = None
        if self.use_ema:
            self.ema_model = self._create_ema_model()
            self.ema_helper = EMA(config["training"]["ema_decay"])

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.epoch_losses: list[float] = []

        # Save directory
        base_save_dir = Path(config["output"]["save_dir"])
        timestamp = datetime.now().strftime("%Y%m%d-%H%M")
        self.save_dir = base_save_dir / timestamp
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.save_dir))

    def _create_ema_model(self) -> nn.Module:
        """创建EMA模型：通过复制原模型结构并加载状态."""
        ema_model = type(self.model)(**self.config["model"]).to(self.device)
        ema_model.load_state_dict(self.model.state_dict())
        return ema_model

    def train_epoch(self) -> float:
        """训练一个epoch，返回平均损失."""
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.dataloader, desc=f"Epoch {self.epoch}")

        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            t = torch.randint(0, self.diffusion.timesteps, (images.shape[0],), device=self.device)

            loss = self.diffusion.p_losses(self.model, images, t, labels, loss_type="l2")

            self.optimizer.zero_grad()
            loss.backward()

            grad_clip = self.config["training"]["gradient_clip"]
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

            self.optimizer.step()

            if self.use_ema and self.ema_helper is not None and self.ema_model is not None:
                self.ema_helper.step_ema(self.ema_model, self.model)

            total_loss += loss.item()
            self.global_step += 1

            if batch_idx % self.config["output"]["log_interval"] == 0:
                self.writer.add_scalar("Loss/train", loss.item(), self.global_step)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(self.dataloader)
        self.writer.add_scalar("Loss/train_epoch", avg_loss, self.epoch)
        self.epoch_losses.append(avg_loss)
        return avg_loss

    @torch.no_grad()
    def sample_images(self, epoch: int) -> None:
        """生成并保存样本图像."""
        model_to_use = self.ema_model if self.use_ema and self.ema_model is not None else self.model
        model_to_use.eval()

        # 可配置的采样标签（默认16个：0-9 + 0-5）
        num_samples = self.config["output"].get("num_samples", 16)
        if num_samples <= 10:
            fixed_labels = list(range(num_samples))
        else:
            # 重复0-9后补充
            fixed_labels = (list(range(10)) * ((num_samples // 10) + 1))[:num_samples]

        y = torch.tensor(fixed_labels, device=self.device, dtype=torch.long)

        samples = self.diffusion.sample(
            model_to_use,
            image_size=self.config["data"]["image_size"],
            batch_size=num_samples,
            channels=self.config["data"].get("channels", 3),
            y=y,
            device=self.device,
        )

        final_sample = samples[-1]
        final_sample = (final_sample + 1) / 2  # [-1,1] -> [0,1]
        final_sample = torch.clamp(final_sample, 0.0, 1.0)

        # Plot grid
        nrow = int(np.ceil(np.sqrt(num_samples)))
        ncol = int(np.ceil(num_samples / nrow))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow))
        axes = axes.flatten() if num_samples > 1 else [axes]

        for i in range(num_samples):
            img = final_sample[i].permute(1, 2, 0).cpu().numpy()
            axes[i].imshow(img)
            axes[i].set_title(f"Label: {fixed_labels[i]}", fontsize=10)
            axes[i].axis("off")

        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        plt.savefig(
            self.save_dir / f"samples_epoch_{epoch:04d}.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    def save_checkpoint(self, epoch: int) -> None:
        """保存检查点."""
        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "epoch_losses": self.epoch_losses,
        }

        if self.use_ema and self.ema_model is not None:
            checkpoint["ema_model_state_dict"] = self.ema_model.state_dict()

        torch.save(checkpoint, self.save_dir / f"checkpoint_epoch_{epoch:04d}.pth")

    def plot_loss_curve(self) -> None:
        """绘制并保存训练损失曲线."""
        if not self.epoch_losses:
            return

        plt.figure(figsize=(10, 6))
        plt.plot(
            range(len(self.epoch_losses)),
            self.epoch_losses,
            label="Train Loss",
            marker="o",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.save_dir / "loss_curve.png", dpi=150)
        plt.close()

    def train(self) -> None:
        """完整训练流程."""
        try:
            for epoch in range(self.epoch, self.config["training"]["epochs"]):
                self.epoch = epoch
                avg_loss = self.train_epoch()
                print(f"Epoch {epoch}: Average Loss = {avg_loss:.6f}")

                if epoch % self.config["output"]["sample_interval"] == 0:
                    self.sample_images(epoch)

                if epoch % self.config["output"]["save_interval"] == 0:
                    self.save_checkpoint(epoch)

        finally:
            self.plot_loss_curve()
            self.writer.close()
