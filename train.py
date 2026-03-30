import json
from types import SimpleNamespace

import model
import torch
from timm.models import create_model
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler
from torch.nn.parallel import DistributedDataParallel as DDP

from stt.config import build_parser, load_config, merge_cli_overrides
from stt.data import build_loaders, build_loss_fn, build_mixup_fn
from stt.engine import build_topoloss, evaluate, train_one_epoch
from stt.utils import (
    append_summary_row,
    cleanup_distributed,
    count_parameters,
    create_output_dir,
    estimate_flops,
    is_main_process,
    resume_checkpoint,
    save_checkpoint,
    save_config,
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
        pretrained=config.get("pretrained", False),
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


def main():
    args = build_parser("Train STT").parse_args()
    config = merge_cli_overrides(load_config(args.config), args)
    state = setup_distributed()
    output_dir = create_output_dir(config)
    logger = setup_logging(output_dir if is_main_process(state) else None)
    set_random_seed(int(config.get("seed", 42)))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for STT training.")

    model_instance = build_model(config, state["device"])
    if state["distributed"]:
        model_instance = DDP(model_instance, device_ids=[state["local_rank"]], find_unused_parameters=False)

    train_loader, eval_loader, train_sampler, _ = build_loaders(config, state)
    mixup_fn = build_mixup_fn(config)
    train_loss_fn = build_loss_fn(config, mixup_fn is not None).to(state["device"])
    eval_loss_fn = torch.nn.CrossEntropyLoss().to(state["device"])
    topo_loss_fn = build_topoloss(model_instance, config)

    optimizer_kwargs = {
        "opt": config.get("opt", "adamw"),
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "momentum": config.get("momentum", 0.9),
    }
    if config.get("opt_eps") is not None:
        optimizer_kwargs["eps"] = config["opt_eps"]
    if config.get("opt_betas") is not None:
        optimizer_kwargs["betas"] = tuple(config["opt_betas"])
    optimizer = create_optimizer_v2(model_instance, **optimizer_kwargs)
    scheduler, num_epochs = create_scheduler(SimpleNamespace(**config), optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=config.get("amp", False))

    start_epoch = 0
    best_metric = None
    best_epoch = None
    last_eval_metrics = None
    if config.get("resume"):
        start_epoch, best_metric = resume_checkpoint(
            model=model_instance,
            optimizer=optimizer,
            scaler=scaler,
            checkpoint_path=config["resume"],
        )
        logger.info("Resumed from %s at epoch %d", config["resume"], start_epoch)

    if is_main_process(state):
        save_config(config, output_dir)
        total_m, trainable_m = count_parameters(unwrap_model(model_instance))
        logger.info("Output dir: %s", output_dir)
        logger.info("Parameters: %.2fM total | %.2fM trainable", total_m, trainable_m)

    try:
        for epoch in range(start_epoch, num_epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_metrics = train_one_epoch(
                model=model_instance,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                criterion=train_loss_fn,
                mixup_fn=mixup_fn,
                topo_loss_fn=topo_loss_fn,
                config=config,
                state=state,
                epoch=epoch,
                logger=logger,
            )
            eval_metrics = evaluate(
                model=model_instance,
                loader=eval_loader,
                criterion=eval_loss_fn,
                config=config,
                state=state,
                logger=logger,
                desc=f"eval {epoch:03d}",
            )
            last_eval_metrics = eval_metrics

            if scheduler is not None:
                scheduler.step(epoch + 1, eval_metrics["top1"])

            if is_main_process(state):
                metric = eval_metrics["top1"]
                is_best = best_metric is None or metric > best_metric
                if is_best:
                    best_metric = metric
                    best_epoch = epoch
                save_checkpoint(
                    output_dir=output_dir,
                    epoch=epoch,
                    model=model_instance,
                    optimizer=optimizer,
                    scaler=scaler,
                    config=config,
                    best_metric=best_metric,
                    is_best=is_best,
                )
                append_summary_row(
                    output_dir,
                    {
                        "epoch": epoch,
                        "train_loss": round(train_metrics["loss"], 6),
                        "eval_loss": round(eval_metrics["loss"], 6),
                        "top1": round(eval_metrics["top1"], 4),
                        "top5": round(eval_metrics["top5"], 4),
                        "kappa": round(eval_metrics["kappa"], 4),
                    },
                )
                logger.info("Best top1 so far: %.2f", best_metric)
    finally:
        cleanup_distributed()

    if not is_main_process(state):
        return

    best_ckpt = output_dir / "model_best.pth.tar"
    total_m, trainable_m = count_parameters(unwrap_model(model_instance))
    final_results = {
        "model": config.get("model", "sdt"),
        "dataset": config["dataset"] if config["dataset"] else "imagefolder",
        "num_classes": config["num_classes"],
        "img_size": config["img_size"],
        "time_steps": config["time_steps"],
        "batch_size": config["batch_size"],
        "epochs": num_epochs,
        "best_epoch": best_epoch,
        "best_test_accuracy": round(best_metric if best_metric is not None else 0.0, 2),
        "final_top1": round(last_eval_metrics["top1"], 2) if last_eval_metrics else 0.0,
        "final_top5": round(last_eval_metrics["top5"], 2) if last_eval_metrics else 0.0,
        "final_kappa": round(last_eval_metrics["kappa"], 2) if last_eval_metrics else 0.0,
        "params_M": round(total_m, 2),
        "trainable_params_M": round(trainable_m, 2),
        "size_MB": round(best_ckpt.stat().st_size / (1024 * 1024), 2) if best_ckpt.exists() else 0.0,
        "flops_G": round(estimate_flops(config), 2),
    }
    with (output_dir / "final_results.json").open("w", encoding="utf-8") as handle:
        json.dump(final_results, handle, indent=4)
    logger.info("Saved final summary to %s", output_dir / "final_results.json")


if __name__ == "__main__":
    main()

