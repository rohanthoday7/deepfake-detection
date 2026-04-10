from pathlib import Path
from typing import Dict, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms() -> Dict[str, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return {"train": train_tf, "val": eval_tf, "test": eval_tf}


def build_dataloaders(dataset_root: str, batch_size: int = 32) -> Tuple[Dict[str, DataLoader], Dict[str, int]]:
    root = Path(dataset_root)
    transforms_map = get_transforms()
    image_datasets = {
        split: datasets.ImageFolder(root / split, transform=transforms_map[split])
        for split in ["train", "val", "test"]
    }
    dataloaders = {
        split: DataLoader(image_datasets[split], batch_size=batch_size, shuffle=(split == "train"), num_workers=2)
        for split in ["train", "val", "test"]
    }
    sizes = {split: len(image_datasets[split]) for split in ["train", "val", "test"]}
    return dataloaders, sizes
