import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def _parse_value(raw: str):
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-c", "--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--data-dir", default=None, help="Override dataset root.")
    parser.add_argument("--output-dir", default=None, help="Override experiment output root.")
    parser.add_argument("--experiment", default=None, help="Override experiment name.")
    parser.add_argument("--resume", default=None, help="Resume training or evaluate from checkpoint.")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--val-batch-size", type=int, default=None, help="Override validation batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs.")
    parser.add_argument("--amp", dest="amp", action="store_true", help="Force AMP on.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Force AMP off.")
    parser.add_argument(
        "--use-topoloss",
        dest="use_topoloss",
        action="store_true",
        help="Force TopoLoss on.",
    )
    parser.add_argument(
        "--no-topoloss",
        dest="use_topoloss",
        action="store_false",
        help="Force TopoLoss off.",
    )
    parser.add_argument(
        "--set",
        nargs=2,
        action="append",
        metavar=("KEY", "VALUE"),
        default=[],
        help="Override an arbitrary config key. VALUE is parsed as YAML.",
    )
    parser.set_defaults(amp=None, use_topoloss=None)
    return parser


def load_config(path: str | Path) -> dict:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {config_path} must be a mapping.")
    config["config_path"] = str(config_path.resolve())
    return config


def merge_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    merged = deepcopy(config)
    direct_fields = [
        "data_dir",
        "output_dir",
        "experiment",
        "resume",
        "workers",
        "batch_size",
        "val_batch_size",
        "epochs",
        "amp",
        "use_topoloss",
    ]
    for field in direct_fields:
        value = getattr(args, field, None)
        if value is not None:
            merged[field] = value

    for key, raw_value in args.set:
        merged[key] = _parse_value(raw_value)

    return merged
