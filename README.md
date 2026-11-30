# CIFAR-10 CNN Image Classifier

[![Synthetic CPU checks](https://github.com/nlmehmet/cnn-image-classifier/actions/workflows/validation.yml/badge.svg?branch=main)](https://github.com/nlmehmet/cnn-image-classifier/actions/workflows/validation.yml)

[Verified development CI](https://github.com/nlmehmet/cnn-image-classifier/actions/runs/46382928477) · Current main status is shown by the badge.

A PyTorch image-classification study comparing data augmentation, batch normalization and dropout in a compact convolutional neural network. The repository includes training, checkpointing, evaluation, inference and synthetic-data workflow tests.

[Original Turkish documentation and full CLI reference](README.tr.md)

## Historical results

| Configuration | Best historical test accuracy |
| --- | ---: |
| baseline | 77.15% |
| aug_drop | 77.86% |
| aug_bn_drop | 79.14% |
| aug | 80.16% |
| aug_bn | 81.94% |

**Important:** these archived experiments selected the best epoch using test accuracy. They may be optimistic and are not evidence of the corrected validation-based pipeline's accuracy. The separate bounded real-data pilot below uses validation-based checkpoint selection.

![Archived training curves](results/curves.png)
![Archived confusion matrix](results/confusion_matrix.png)

## Architecture and workflow

Three convolutional blocks (32, 64, 128 channels), optional batch normalization, ReLU and max pooling feed a two-layer classifier. Training uses cross-entropy, Adam and cosine learning-rate scheduling.

```mermaid
flowchart LR
  D["CIFAR-10 training split"] --> T["Training subset + augmentation"]
  D --> V["Validation subset"]
  T --> M["CNN training"]
  V --> S["Select best checkpoint"]
  M --> S
  S --> E["Final test evaluation"]
  S --> P["Single-image prediction"]
```

The revised pipeline separates 45,000 training and 5,000 validation images by default, selects a checkpoint by validation accuracy and evaluates the 10,000-image test set after training. Historical and revised results should be kept separate.

## Getting started

Python 3.12 was used for prior verification. In a virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/train.py --name demo --epochs 1 --workers 0 --results-dir runs/results --models-dir runs/models
python src/predict.py --image example.jpg --model runs/models/demo.pt --top-k 3
```

Training downloads CIFAR-10; tests use synthetic data. No pretrained weights are shipped. Prediction scores are softmax values, not calibrated confidence.

To visualize archived curves without training or downloading the dataset:

```bash
python src/evaluate.py --curves-only --output-dir /tmp/cnn-plots
```

## Engineering scope

The tests cover data splitting, training and checkpoint lifecycle, validation-only selection, final test measurement, CLI inference and output paths. The multi-seed runner is now on main. The prespecified three-seed 15-epoch study below completed. Calibration, independent dataset evaluation and real-world generalization remain future work. No repository license has been selected.

## Prespecified multi-seed experiment runner

```bash
python src/seed_study.py --output-dir runs/study-01 --data-dir data --seeds 42 43 44 --epochs 15 --augment --bn
```

Choose a fresh output directory. The fixed configuration is trained for every seed, each with validation-based checkpoint selection and one final test evaluation. The summary reports every result, arithmetic means, sample standard deviations, versions, and hashes of source and output files. Seeds vary both split and initialization; this is not a fixed-split comparison. The one-epoch, two-seed CPU workflow is a pilot, not a replacement for the historical 15-epoch results or a claim of equivalent accuracy. Do not choose configurations based on these test scores.

### Verified real-data pilot

[Two-seed CPU pilot (one epoch per seed)](https://github.com/nlmehmet/cnn-image-classifier/actions/runs/46376041094) completed on CIFAR-10: validation accuracies 56.66% and 61.94%; held-out test accuracies 56.93% and 61.45%. Mean test accuracy: 59.19% (sample standard deviation 3.20 percentage points). This is a smoke-scale experiment, not a full training benchmark or evidence of superiority over archived configurations. Use distinct experiment names/output folders; training rejects existing result/checkpoint paths before dataset loading.

### Verified 15-epoch study — 30 November 2026

Three prespecified seeds, fixed augmentation and batch normalization, no dropout, validation-selected checkpoints, one held-out test evaluation per run.

| Seed | Best validation accuracy | Held-out test accuracy |
| --- | ---: | ---: |
| 42 | 82.38% | 81.61% |
| 43 | 82.84% | 81.35% |
| 44 | 81.16% | 81.39% |

**Mean held-out test accuracy: 81.45% ± 0.14 percentage points (sample standard deviation, n=3).** This is not a confidence interval or proof of generalization beyond CIFAR-10. Both initialization and training/validation split vary by seed.

[Passing training CI](https://github.com/nlmehmet/cnn-image-classifier/actions/runs/46492751718) · [Permanent study summary](results/three_seed_2026-11-30.json). The summary records software versions and source/output hashes; checkpoints are not distributed. Historical test-selected results are not directly comparable.
