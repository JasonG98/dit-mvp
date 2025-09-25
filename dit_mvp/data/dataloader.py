from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ..utils import ROOT


def get_dataloader(dataset_name="MNIST", data_path=ROOT / "data", batch_size=32, image_size=32):
    """获取数据加载器."""
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # 归一化到[-1,1]
        ]
    )

    if dataset_name.upper() == "CIFAR10":
        dataset = datasets.CIFAR10(root=data_path, train=True, download=True, transform=transform)
    elif dataset_name.upper() == "CIFAR100":
        dataset = datasets.CIFAR100(root=data_path, train=True, download=True, transform=transform)
    elif dataset_name.upper() == "MNIST":
        transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.Grayscale(3),  # 转换为3通道
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        dataset = datasets.MNIST(root=data_path, train=True, download=True, transform=transform)
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    return dataloader
