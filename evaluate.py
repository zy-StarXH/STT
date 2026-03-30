import json
from pathlib import Path

import model
import torch
from timm.models import create_model

from stt.config import build_parser, load_config, merge_cli_overrides
from stt.data import build_loaders
from stt.engine import evaluate
from stt.utils import (
    cleanup_distributed,
    count_parameters,
    estimate_flops,
    model_size_mb,
    safe_torch_load,
    set_random_seed,
    setup_distributed,
    setup_logging,
    unwrap_model,
)


def build_model(config: dict, device: torch.device) -> torch.nn.Module:
    network = create_model(
        config.get("model", "sdt"),
        T=config["time_steps"],
        chunk_size=config["chunk_size"],
        pretrained=False,
        drop_rate=config.get("drop", 0.0),
        drop_path_rate=config.get("drop_path", 0.0),
        num_heads=config["num_heads"],
        num_classes=config["num_classes"],
        pooling_stat=config["pooling_stat"],
        img_size_h=config["img_size"],
        img_size_w=config["img_size"],
        patch_size=config.get("patch_size"),
        embed_dims=config["dim"],
        mlp_ratios=config["mlp_ratio"],
        in_channels=config["in_channels"],
        qkv_bias=False,
        depths=config["layer"],
        sr_ratios=1,
        spike_mode=config.get("spike_mode", "lif"),
        dvs_mode=False,
        TET=config.get("TET", False),
        attention_mode=config.get("attention_mode", "STAtten"),
    )
    network.to(device)
    return network


def load_checkpoint(model_instance: torch.nn.Module, checkpoint_path: str) -> None:
    checkpoint = safe_torch_load(checkpoint_path)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    unwrap_model(model_instance).load_state_dict(state_dict, strict=False)


def main():
    args = build_parser("Evaluate STT").parse_args()
    if not args.resume:
        raise ValueError("--resume is required for evaluation.")
    config = merge_cli_overrides(load_config(args.config), args)
    state = setup_distributed()
    output_dir = Path(args.resume).resolve().parent
    logger = setup_logging(output_dir=output_dir, filename="evaluate.log")
    set_random_seed(int(config.get("seed", 42)))

    model_instance = build_model(config, state["device"])
    load_checkpoint(model_instance, args.resume)
    _, eval_loader, _, class_names = build_loaders(config, state)
    criterion = torch.nn.CrossEntropyLoss().to(state["device"])
    metrics = evaluate(
        model=model_instance,
        loader=eval_loader,
        criterion=criterion,
        config=config,
        state=state,
        logger=logger,
        desc="evaluate",
    )

    params_m, trainable_m = count_parameters(model_instance)
    results = {
        "checkpoint": str(Path(args.resume).resolve()),
        "dataset": config["dataset"] if config["dataset"] else "imagefolder",
        "num_classes": config["num_classes"],
        "classes": class_names,
        "top1": round(metrics["top1"], 2),
        "top5": round(metrics["top5"], 2),
        "kappa": round(metrics["kappa"], 2),
        "params_M": round(params_m, 2),
        "trainable_params_M": round(trainable_m, 2),
        "size_MB": round(model_size_mb(args.resume), 2),
        "flops_G": round(estimate_flops(config), 2),
    }

    output_path = Path(args.resume).with_name("test_results.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=4)
    logger.info("Saved evaluation summary to %s", output_path)
    cleanup_distributed()


if __name__ == "__main__":
    main()
