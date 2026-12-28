# BioVid: Audio-Visual Speaker Identification

A two-person academic project comparing audio, lip-image and fused neural networks for identifying 43 known speakers from short video clips. Monte Carlo Dropout is used to estimate predictive uncertainty.

> **Status of the results.** The figures below are **legacy validation results**. Each validation fold was also used to choose the checkpoint and adjust the learning rate, so they are optimistic. There is no independent test result yet. See [Limitations](#limitations).

## Dataset

[BioVid](https://github.com/spatam/BioVid) contains 650 clips of 43 speakers saying single words. Most speakers have 13 clips. The dataset is not included in this repository.

- **Audio:** Mel spectrograms, normalised per clip.
- **Video:** 16 frames of the cropped lip region, resized to 128×64.

## Models

| Model | Parameters | Notes |
|---|---:|---|
| Light audio | ~153K | Three convolutional blocks and global average pooling |
| Reference audio | ~18.6M | Based on the CNN of Spata et al. (2025), reimplemented by us |
| Light video | ~153K | Same encoder applied to each frame; frame features are averaged |
| Fusion | ~372K | Audio and video features concatenated before classification |

The video model averages its frame features, so it ignores frame order. It uses lip appearance, not lip movement.

## Legacy validation results

Five-fold stratified cross-validation over clips, 30 MC Dropout passes. The ± values are standard deviations across folds.

| Model | Validation accuracy | EER |
|---|---:|---:|
| Light audio | 28.5% ± 4.0 | 10.63% |
| Reference audio | 81.8% ± 2.5 | 1.54% |
| Light video | 87.5% ± 2.2 | 0.39% |
| Fusion | 94.0% ± 2.9 | 0.19% |

Other runs of the fusion model gave 88.3%, 90.9% and 91.4%. Their exact settings were not all recorded. The dashboard's uncertainty page uses the 88.3% run. Training was not seeded, so differences of a few points should not be over-interpreted. EER is averaged over speakers with only 2–6 positive clips per fold, so it is a coarse estimate.

Within this protocol, the small lip-image model scored higher than the much larger audio model. Our reimplementation of the reference audio model stayed below the 93.27% reported in the original paper.

## Limitations

- **No independent test set.** Checkpoint selection, learning-rate scheduling and reporting used the same folds.
- **Clips are not independent.** Most speakers were recorded in a single short session. Clips recorded seconds apart appear in both training and validation, so identity is confounded with lighting, background and device.
- **Closed set.** All 43 speakers appear in training and validation. The models cannot recognise unknown speakers.
- **Not an authentication system.** Liveness and spoofing were not tested.
- **Uncertainty is not calibrated.** Calibration was not measured.
- **The accompanying report** says that no speaker appears in both training and validation folds. That is incorrect.

A corrected experiment is planned, with separate training, validation and test partitions and words held out per speaker.

## Repository

```text
src/         training, models, preprocessing and metrics
results/     legacy checkpoints, histories, predictions and metrics
dashboard/   Streamlit dashboard for the saved results
docs/        project documentation
```

## Setup

Requires Python and `ffmpeg`. The legacy models were trained on a Kaggle Tesla T4 with PyTorch 2.9.

```bash
pip install -r requirements.txt
cd src
python train.py --mode audio --epochs 200 --batch_size 32
python train.py --mode audio --paper --epochs 100 --batch_size 32 --dropout_p 0.2
python train.py --mode video --epochs 200 --batch_size 16
python train.py --mode multimodal --epochs 200 --batch_size 16
```

These commands run the legacy protocol. Training is not seeded, so results will differ from the table. By default the script writes to `results/`: pass a different `--results_dir` to keep the saved results.

```bash
cd dashboard
streamlit run overview_dashboard.py
```

## Authors

Nicolò Occhino and Francesca Calcagno, University of Catania.
