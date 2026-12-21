# Capsule Endoscopy AI: Automatic Classification of GI-Tract Regions

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8m--cls-111F68)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A capsule endoscope records thousands of frames as it travels through the gut, and doctors have to know **where** each frame was taken. This project trains an image classifier that labels a frame as one of three GI-tract regions:

**stomach · small intestine · large intestine**

The model is **YOLOv8m-cls** (ImageNet-pretrained), fine-tuned on images regrouped from the public **GastroVision** dataset.

---

## Results

On the validation split (**1,026 images**):

| Metric | Score |
|---|---|
| **Top-1 accuracy** | **92.6%** |

| Region | Precision | Recall | Images |
|---|---|---|---|
| Stomach | 0.97 | **0.96** | 396 |
| Small intestine | 0.89 | **0.94** | 398 |
| Large intestine | 0.91 | **0.84** | 232 |

![Confusion matrix](results/confusion_matrix.png)
![Training curves](results/training_curves.png)

**Main error:** large intestine predicted as small intestine (36 of 232 images). The large intestine is also the smallest class (1,159 images versus about 1,980 for each of the other two).

### Honest notes
- There is **no separate test set**. The 20% split was used both to pick the best epoch and to report the score above, so 92.6% is a validation score and may be slightly optimistic.
- The split is random per image. Images from the same patient may fall in both train and validation.
- GastroVision images come from standard endoscopy. The model has **not yet been tested on real capsule-endoscopy video frames**; that is the next step.
- This is a research project, **not a medical device**.

---

## Method

**Data:** 5,128 images (stomach 1,979 · small intestine 1,990 · large intestine 1,159), split **80/20** per class (`random_state=42`) into 4,102 train and 1,026 validation images.

**Training (Ultralytics):**

| Setting | Value |
|---|---|
| Model | `yolov8m-cls.pt` (pretrained) |
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | up to 100, early stopping with patience 15 → stopped at epoch 35 |
| Best epoch | 20 |
| Regularisation | dropout 0.3, RandAugment, MixUp 0.2, random erasing 0.4, horizontal flip |
| Optimizer | Ultralytics `auto` (lr0 0.01), seed 42, deterministic |
| Hardware | CPU (about 10 min per epoch) |

The full settings are in [`results/args.yaml`](results/args.yaml), and the per-epoch log is in [`results/results.csv`](results/results.csv).

---

## Data

The images are **not included** here because they are medical images. They come from the public **GastroVision** dataset:

- https://github.com/DebeshJha/GastroVision

Group the images into three folders and zip them as `data/GastroImages.zip`:

```
GastroImages/
├── Stomach/
├── Small Intestine/
└── Large Intestine/
```

The notebook then renames the folders and makes the train/val split.

---

## Model weights

Download `best.pt` (30 MB) from the [v1.0 release](https://github.com/FaranSaeed/capsule-endoscopy-project/releases/tag/v1.0):

```bash
mkdir weights
curl -L -o weights/best.pt https://github.com/FaranSaeed/capsule-endoscopy-project/releases/download/v1.0/best.pt
```

## How to run

```bash
git clone https://github.com/FaranSaeed/capsule-endoscopy-project.git
cd capsule-endoscopy-project
pip install -r requirements.txt

# predict on one image or a whole folder
python src/predict.py path/to/image.jpg
```

To retrain, run `notebooks/capsule_gi_region_classification.ipynb` from top to bottom.

---

## Repository structure

```
capsule-endoscopy-project/
├── notebooks/
│   └── capsule_gi_region_classification.ipynb   # extract → split → train
├── src/
│   └── predict.py                               # inference on images or folders
├── results/                                     # curves, confusion matrices, per-epoch log, training args
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT. See [LICENSE](LICENSE).
