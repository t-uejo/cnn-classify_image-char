# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This project contains two independent CNN classifiers built with Keras/TensorFlow:

1. **Image classifier** (`script/image_classify.py`) — classifies images by gender (man/woman) using a sequential CNN trained on illustrations from irasutoya.
2. **Character/text classifier** (`script/char_cnn.py`) — classifies Japanese text by author (e.g., Dazai Osamu vs. Natsume Soseki) using a character-level CNN with multi-filter convolutions over Unicode codepoint embeddings.

## Environment

All scripts run inside Docker using Python 3.10 with TensorFlow 2.12.1 and Keras 2.12.0.

**Build the image:**
```bash
docker build -t cnn-classify .
```

**Run a script (mount project root to /mnt/local):**
```bash
docker run --rm -v $(pwd):/mnt/local cnn-classify python script/image_classify.py --data data/image --result model_image.h5
docker run --rm -v $(pwd):/mnt/local cnn-classify python script/char_cnn.py --data data/text --result model_char.h5
```

## Data Setup

**Download images** (run from `data/` directory; CSVs contain one URL per line):
```bash
cd data && python download_image.py man.csv woman.csv
```
This populates `data/image/man/` and `data/image/woman/` with PNG files.

**Text data** is stored as plain UTF-8 files, one per author, under `data/text/`. Each file contains one sentence/line.

## Architecture Notes

### Image classifier (`image_classify.py`)
- Sequential CNN: Conv2D(64) → MaxPool → Conv2D(128) → MaxPool → Dense(128) → Dense(n_classes, softmax)
- Input: 32×32 RGB images; classes are discovered dynamically by listing subdirectories of `--data`
- Uses `ImageDataGenerator` with augmentation (rotation, shift, flip) and 30% validation split

### Character CNN (`char_cnn.py`)
- Input: Unicode codepoint sequences of fixed length (default 300); embedding dim 128
- Parallel Conv2D branches with filter sizes (2, 3, 4, 5), each followed by max-over-time pooling — outputs concatenated and fed through Dense(64) + Dropout(0.5) → sigmoid (binary classification)
- Vocabulary: Unicode range 0x0000–0xFFFF (no explicit tokenizer needed)
- Classes are balanced by down-sampling to the minority class count
- Learning rate decays linearly from `lr` to `lr * 0.01` over epochs via `LearningRateScheduler`
