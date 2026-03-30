import csv
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import cohen_kappa_score
from timm.utils import accuracy


def setup_logging(output_dir: Path | None = None, filename: str = "train.log") -> logging.Logger:
    logger = logging.getLogger("stt")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(output_dir / filename, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_distributed() -> dict:
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank = 0
        world_size = 1
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return {
        "distributed": distributed,
        "local_rank": local_rank,
        "rank": rank,
        "world_size": world_size,
        "device": device,
    }


def cleanup_distributed() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def is_main_process(state: dict) -> bool:
    return state["rank"] == 0


def reduce_tensor(value: torch.Tensor, state: dict) -> torch.Tensor:
    if not state["distributed"]:
        return value
    reduced = value.clone()
    torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
    reduced /= state["world_size"]
    return reduced


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def create_output_dir(config: dict) -> Path:
    root = Path(config.get("output_dir", "./outputs"))
    experiment = config.get("experiment")
    if not experiment:
        config_name = Path(config["config_path"]).stem
        experiment = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{config_name}"
    return root / experiment


def save_config(config: dict, output_dir: Path) -> None:
    with (output_dir / "args.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def append_summary_row(output_dir: Path, row: dict) -> None:
    summary_path = output_dir / "summary.csv"
    write_header = not summary_path.exists()
    with summary_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def safe_torch_load(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_checkpoint(
    output_dir: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    config: dict,
    best_metric: float,
    is_best: bool,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "state_dict": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "config": config,
        "best_metric": best_metric,
    }
    torch.save(checkpoint, output_dir / "last.pth.tar")
    if is_best:
        torch.save(checkpoint, output_dir / "model_best.pth.tar")


def resume_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.cuda.amp.GradScaler | None,
    checkpoint_path: str,
) -> tuple[int, float | None]:
    checkpoint = safe_torch_load(checkpoint_path)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    unwrap_model(model).load_state_dict(state_dict, strict=False)

    start_epoch = 0
    best_metric = None
    if isinstance(checkpoint, dict):
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_metric = checkpoint.get("best_metric")
        if optimizer is not None and checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
    return start_epoch, best_metric


def count_parameters(model: torch.nn.Module) -> tuple[float, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def model_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / (1024 * 1024)


def estimate_flops(config: dict) -> float:
    img_size = int(config["img_size"])
    in_channels = int(config["in_channels"])
    embed_dims = int(config["dim"])
    num_layers = int(config["layer"])
    mlp_ratio = float(config["mlp_ratio"])
    num_heads = int(config["num_heads"])
    pooling_stat = str(config["pooling_stat"])
    time_steps = int(config["time_steps"])
    num_classes = int(config["num_classes"])

    total_flops = 0.0
    height = img_size
    width = img_size

    stages = [
        (in_channels, embed_dims // 8),
        (embed_dims // 8, embed_dims // 4),
        (embed_dims // 4, embed_dims // 2),
        (embed_dims // 2, embed_dims),
    ]
    for stage_index, (c_in, c_out) in enumerate(stages):
        total_flops += 2 * c_out * c_in * 3 * 3 * height * width
        if pooling_stat[stage_index] == "1":
            height //= 2
            width //= 2

    total_flops += 2 * embed_dims * embed_dims * 3 * 3 * height * width

    tokens = height * width
    head_dim = embed_dims // num_heads
    hidden_dim = int(embed_dims * mlp_ratio)
    for _ in range(num_layers):
        total_flops += 3 * (2 * embed_dims * embed_dims * height * width)
        total_flops += num_heads * 2 * head_dim * tokens * head_dim
        total_flops += num_heads * 2 * tokens * head_dim * head_dim
        total_flops += 2 * embed_dims * embed_dims * height * width
        total_flops += 2 * hidden_dim * embed_dims * height * width
        total_flops += 2 * embed_dims * hidden_dim * height * width

    total_flops += 2 * num_classes * embed_dims
    return (total_flops * time_steps) / 1e9


def topk_accuracy(output: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    max_topk = min(5, output.shape[1])
    acc1, acck = accuracy(output, target, topk=(1, max_topk))
    top5 = acck if max_topk == 5 else acc1.new_tensor(100.0)
    return acc1.item(), top5.item()


def kappa_score(predictions: list[int], targets: list[int]) -> float:
    return cohen_kappa_score(targets, predictions) * 100.0
