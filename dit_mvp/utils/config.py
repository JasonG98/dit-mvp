import argparse

import torch
import yaml


def load_config(config_path: str):
    """加载YAML配置文件."""
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config


def get_args():
    """获取命令行参数."""
    parser = argparse.ArgumentParser(description="Diffusion Transformer Training")
    parser.add_argument("--config", type=str, default="configs/dit_small.yaml", help="配置文件路径")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    return parser.parse_args()
