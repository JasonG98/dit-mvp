import torch

from dit_mvp.data.dataloader import get_dataloader
from dit_mvp.diffusion.diffusion import DiffusionProcess
from dit_mvp.models.dit.diffusion_transformer import DiffusionTransformer
from dit_mvp.training.trainer import DiffusionTrainer
from dit_mvp.utils.config import get_args, load_config


def main():
    # 获取参数和配置
    args = get_args()
    config = load_config(args.config)

    # 设置设备
    device = torch.device(args.device)
    print(f"使用设备: {device}")

    # 初始化扩散过程
    diffusion = DiffusionProcess(
        timesteps=config["diffusion"]["timesteps"],
        beta_schedule=config["diffusion"]["beta_schedule"],
        objective=config["diffusion"]["objective"],
    )

    # 初始化模型
    if config["model"]["type"] == "DiT":
        model = DiffusionTransformer(
            img_size=config["data"]["image_size"],
            patch_size=config["model"]["patch_size"],
            in_channels=config["model"]["in_channels"],
            hidden_size=config["model"]["hidden_size"],
            depth=config["model"]["depth"],
            num_heads=config["model"]["num_heads"],
            mlp_ratio=config["model"]["mlp_ratio"],
        )
    else:
        raise ValueError(f"不支持的模型类型: {config['model']['type']}")

    print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")

    # 数据加载器
    dataloader = get_dataloader(
        dataset_name=config["data"]["dataset"],
        data_path=config["data"]["data_path"],
        batch_size=config["training"]["batch_size"],
        image_size=config["data"]["image_size"],
    )

    # 训练器
    trainer = DiffusionTrainer(model, diffusion, dataloader, config, device)

    # 开始训练
    print("开始训练Diffusion Transformer...")
    trainer.train()
    print("训练完成!")


if __name__ == "__main__":
    main()
