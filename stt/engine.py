from collections import OrderedDict

import torch
from spikingjelly.clock_driven import functional
from tqdm import tqdm

from topoloss import LaplacianPyramid, TopoLoss

from .utils import kappa_score, reduce_tensor, topk_accuracy, unwrap_model


def tet_loss(outputs, labels, criterion, means, lamb):
    time_steps = outputs.size(0)
    loss_es = sum(criterion(outputs[t], labels) for t in range(time_steps)) / time_steps
    if lamb == 0:
        return loss_es
    target = torch.zeros_like(outputs).fill_(means)
    loss_mmd = torch.nn.functional.mse_loss(outputs, target)
    return (1 - lamb) * loss_es + lamb * loss_mmd


def build_topoloss(model, config):
    if not config.get("use_topoloss", False):
        return None
    base_model = unwrap_model(model)
    topo_losses = [
        LaplacianPyramid.from_layer(
            model=base_model,
            layer=base_model.head,
            factor_h=config["topoloss_factor_h"],
            factor_w=config["topoloss_factor_w"],
            scale=config["topoloss_scale"],
        )
    ]
    return TopoLoss(losses=topo_losses)


def forward_with_loss(model, inputs, targets, criterion, config, topo_loss_fn=None):
    outputs, _ = model(inputs, hook=None)
    if config.get("TET", False):
        loss = tet_loss(
            outputs=outputs,
            labels=targets,
            criterion=criterion,
            means=config.get("TET_means", 1.0),
            lamb=config.get("TET_lamb", 0.0),
        )
        logits = outputs.mean(0)
    else:
        logits = outputs
        loss = criterion(logits, targets)

    if topo_loss_fn is not None:
        loss = loss + topo_loss_fn.compute(model=unwrap_model(model))
    return logits, loss


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    criterion,
    mixup_fn,
    topo_loss_fn,
    config,
    state,
    epoch,
    logger,
):
    model.train()
    if mixup_fn is not None and config.get("mixup_off_epoch", 0) and epoch >= config["mixup_off_epoch"]:
        mixup_fn.mixup_enabled = False

    loss_sum = 0.0
    sample_count = 0
    progress = tqdm(loader, disable=not state["rank"] == 0, desc=f"train {epoch:03d}")
    for inputs, targets in progress:
        inputs = inputs.to(state["device"], non_blocking=True).float()
        targets = targets.to(state["device"], non_blocking=True)
        if mixup_fn is not None:
            inputs, targets = mixup_fn(inputs, targets)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=config.get("amp", False)):
            _, loss = forward_with_loss(model, inputs, targets, criterion, config, topo_loss_fn)

        scaler.scale(loss).backward()
        if config.get("clip_grad") is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad"])
        scaler.step(optimizer)
        scaler.update()
        functional.reset_net(model)

        reduced_loss = reduce_tensor(loss.detach(), state)
        batch_size = inputs.shape[0]
        loss_sum += reduced_loss.item() * batch_size
        sample_count += batch_size
        progress.set_postfix(loss=f"{reduced_loss.item():.4f}")

    epoch_loss = loss_sum / max(sample_count, 1)
    logger.info("Epoch %d train loss: %.4f", epoch, epoch_loss)
    return OrderedDict([("loss", epoch_loss)])


@torch.no_grad()
def evaluate(model, loader, criterion, config, state, logger, desc="eval"):
    model.eval()
    loss_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    sample_count = 0
    predictions = []
    targets_list = []

    progress = tqdm(loader, disable=not state["rank"] == 0, desc=desc)
    for inputs, targets in progress:
        inputs = inputs.to(state["device"], non_blocking=True).float()
        targets = targets.to(state["device"], non_blocking=True)
        with torch.cuda.amp.autocast(enabled=config.get("amp", False)):
            logits, loss = forward_with_loss(model, inputs, targets, criterion, config, topo_loss_fn=None)

        functional.reset_net(model)
        reduced_loss = reduce_tensor(loss.detach(), state)
        batch_size = inputs.shape[0]
        acc1, acc5 = topk_accuracy(logits, targets)

        loss_sum += reduced_loss.item() * batch_size
        top1_sum += acc1 * batch_size
        top5_sum += acc5 * batch_size
        sample_count += batch_size

        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets_list.extend(targets.cpu().tolist())

        progress.set_postfix(acc1=f"{acc1:.2f}")

    metrics = OrderedDict(
        [
            ("loss", loss_sum / max(sample_count, 1)),
            ("top1", top1_sum / max(sample_count, 1)),
            ("top5", top5_sum / max(sample_count, 1)),
            ("kappa", kappa_score(predictions, targets_list) if predictions else 0.0),
        ]
    )
    logger.info(
        "%s loss: %.4f | top1: %.2f | top5: %.2f | kappa: %.2f",
        desc,
        metrics["loss"],
        metrics["top1"],
        metrics["top5"],
        metrics["kappa"],
    )
    return metrics
