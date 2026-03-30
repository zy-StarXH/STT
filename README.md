# STT: Spiking Transformer with Topographic Regularization

STT is a compact research codebase for reproducing our spiking transformer experiments with spatial-temporal attention and TopoLoss regularization. This repository keeps the model core, the training pipeline, and the evaluation tools required for our public results while removing unrelated datasets and experiment artifacts.

The public release focuses on two reproducible tracks:

- `CIFAR-10`: a standard benchmark for sanity checks and ablation-friendly experiments.
- `9-class action dataset`: our main task setup based on an `ImageFolder` directory structure.

## Features

- Self-contained STT training and evaluation pipeline.
- Built-in `TopoLoss` package used by the released model.
- Minimal configs for the public tasks only.
- Unified evaluation script for accuracy, top-5, Cohen's kappa, parameter count, model size, and FLOPs estimate.

## Repository Layout

```text
STT/
├── configs/
│   ├── action_9cls/
│   └── cifar10/
├── model/
├── module/
├── stt/
├── topoloss/
├── train.py
├── evaluate.py
└── requirements.txt
```

## Environment

Recommended environment:

- Python 3.10 or 3.11
- CUDA-capable NVIDIA GPU
- PyTorch 1.13.1 or a newer CUDA build verified in your environment

Install dependencies:

```bash
pip install -r requirements.txt
```

If PyTorch is not already installed, install the correct CUDA wheel first from the official PyTorch instructions, then install the remaining requirements.

## Data Preparation

### CIFAR-10

No manual download is required. The dataset is downloaded automatically to `data_dir` on first run.

### 9-class action dataset

Use an `ImageFolder` layout:

```text
your_dataset_root/
├── train/
│   ├── class_0/
│   ├── class_1/
│   └── ...
└── val/
    ├── class_0/
    ├── class_1/
    └── ...
```

Set `data_dir` in the config to `your_dataset_root`.

## Training

### CIFAR-10

```bash
python train.py -c configs/cifar10/stt_cifar10.yml
```

### 9-class action dataset, 256-dim model

```bash
python train.py -c configs/action_9cls/stt_action9_256.yml
```

### 9-class action dataset, 768-dim model

```bash
python train.py -c configs/action_9cls/stt_action9_768.yml
```

For multi-GPU training, use `torchrun`:

```bash
torchrun --nproc_per_node=4 train.py -c configs/action_9cls/stt_action9_768.yml
```

Useful overrides:

```bash
python train.py -c configs/action_9cls/stt_action9_256.yml --data-dir /path/to/data --output-dir ./outputs
python train.py -c configs/cifar10/stt_cifar10.yml --no-topoloss
python train.py -c configs/action_9cls/stt_action9_256.yml --set batch_size 64
```

## Evaluation

Evaluate a trained checkpoint with the same config used for training:

```bash
python evaluate.py -c configs/action_9cls/stt_action9_256.yml --resume outputs/stt-action9-256/model_best.pth.tar
python evaluate.py -c configs/cifar10/stt_cifar10.yml --resume outputs/stt-cifar10/model_best.pth.tar
```

The evaluation script writes `test_results.json` next to the checkpoint.

## Expected Outputs

Each training run creates:

- `args.yaml`: resolved run configuration
- `summary.csv`: per-epoch validation summary
- `last.pth.tar`: latest checkpoint
- `model_best.pth.tar`: best checkpoint by top-1 accuracy
- `final_results.json`: compact training summary

## Acknowledgements

This repository is built on top of ideas and code structures from:

- STAtten / Spike-Driven Transformer
- SpikingJelly
- TopoLoss

Please keep the original academic attributions when using or extending this code.

## Citation

If this code is useful in your work, please cite our paper and the upstream works it builds on.
