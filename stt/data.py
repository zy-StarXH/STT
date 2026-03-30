import os

import torch
from timm.data import Mixup, create_transform
from timm.loss import BinaryCrossEntropy, LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.datasets import CIFAR10, ImageFolder


def _as_tuple(values):
    return tuple(values) if values is not None else None


def build_datasets(config: dict):
    input_size = (config["in_channels"], config["img_size"], config["img_size"])
    train_transform = create_transform(
        input_size=input_size,
        is_training=True,
        no_aug=config.get("no_aug", False),
        scale=_as_tuple(config.get("scale")),
        ratio=_as_tuple(config.get("ratio")),
        hflip=config.get("hflip", 0.5),
        vflip=config.get("vflip", 0.0),
        color_jitter=config.get("color_jitter", 0.0),
        auto_augment=config.get("aa"),
        interpolation=config.get("train_interpolation", config.get("interpolation", "bicubic")),
        mean=_as_tuple(config.get("mean")),
        std=_as_tuple(config.get("std")),
        re_prob=config.get("reprob", 0.0),
        re_mode=config.get("remode", "const"),
        re_count=config.get("recount", 1),
    )
    eval_transform = create_transform(
        input_size=input_size,
        is_training=False,
        interpolation=config.get("interpolation", "bicubic"),
        mean=_as_tuple(config.get("mean")),
        std=_as_tuple(config.get("std")),
        crop_pct=config.get("crop_pct", 1.0),
    )

    dataset_name = config["dataset"]
    data_dir = config["data_dir"]
    if dataset_name == "torch/cifar10":
        train_dataset = CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
        eval_dataset = CIFAR10(root=data_dir, train=False, download=True, transform=eval_transform)
        class_names = train_dataset.classes
    elif dataset_name in ("", "imagefolder"):
        train_root = os.path.join(data_dir, config.get("train_split", "train"))
        eval_root = os.path.join(data_dir, config.get("val_split", "val"))
        train_dataset = ImageFolder(root=train_root, transform=train_transform)
        eval_dataset = ImageFolder(root=eval_root, transform=eval_transform)
        class_names = train_dataset.classes
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'.")

    if len(class_names) != int(config["num_classes"]):
        raise ValueError(
            f"Configured num_classes={config['num_classes']} but dataset exposes {len(class_names)} classes."
        )
    return train_dataset, eval_dataset, class_names


def build_loaders(config: dict, state: dict):
    train_dataset, eval_dataset, class_names = build_datasets(config)
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if state["distributed"] else None
    eval_sampler = DistributedSampler(eval_dataset, shuffle=False) if state["distributed"] else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=config["workers"],
        pin_memory=True,
        drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.get("val_batch_size", config["batch_size"]),
        sampler=eval_sampler,
        shuffle=False,
        num_workers=config["workers"],
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, eval_loader, train_sampler, class_names


def build_mixup_fn(config: dict):
    cutmix_minmax = config.get("cutmix_minmax")
    mixup_active = config.get("mixup", 0.0) > 0 or config.get("cutmix", 0.0) > 0 or cutmix_minmax is not None
    if not mixup_active:
        return None
    return Mixup(
        mixup_alpha=config.get("mixup", 0.0),
        cutmix_alpha=config.get("cutmix", 0.0),
        cutmix_minmax=cutmix_minmax,
        prob=config.get("mixup_prob", 1.0),
        switch_prob=config.get("mixup_switch_prob", 0.5),
        mode=config.get("mixup_mode", "batch"),
        label_smoothing=config.get("smoothing", 0.1),
        num_classes=config["num_classes"],
    )


def build_loss_fn(config: dict, mixup_active: bool):
    if mixup_active:
        if config.get("bce_loss", False) or config.get("bce-loss", False):
            return BinaryCrossEntropy(target_threshold=config.get("bce_target_thresh"))
        return SoftTargetCrossEntropy()
    if config.get("smoothing", 0.0):
        return LabelSmoothingCrossEntropy(smoothing=config["smoothing"])
    return torch.nn.CrossEntropyLoss()
