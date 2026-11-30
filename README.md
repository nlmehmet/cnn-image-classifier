# CIFAR-10 CNN Image Classifier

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

**Important:** these archived experiments selected the best epoch using test accuracy. They may be optimistic and are not evidence of the corrected validation-based pipeline's accuracy. No new CIFAR-10 training is claimed here.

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

The tests cover data splitting, training and checkpoint lifecycle, validation-only selection, final test measurement, CLI inference and output paths. Further work: multi-seed experiments, uncertainty reporting, calibration and real-world generalization. No repository license has been selected.

## Prespecified multi-seed experiment runner

```bash
python src/seed_study.py --output-dir runs/study-01 --data-dir data --seeds 42 43 44 --epochs 15 --augment --bn
```

Choose a fresh output directory. The fixed configuration is trained for every seed, each with validation-based checkpoint selection and one final test evaluation. The summary reports every result, arithmetic means, sample standard deviations, versions, and hashes of source and output files. Seeds vary both split and initialization; this is not a fixed-split comparison. The one-epoch, two-seed CPU workflow is a pilot, not a replacement for the historical 15-epoch results or a claim of equivalent accuracy. Do not choose configurations based on these test scores.
