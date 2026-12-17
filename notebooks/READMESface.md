# SFace results — Yale Face Database

Face identification on the Yale Face Database using pretrained **SFace** embeddings and a **Linear SVM**.
Notebook: `notebooks/SFace.ipynb` (Google Colab, T4 GPU). Counterpart: `results/arcface/`.

## Setup

| Item | Value |
|---|---|
| Dataset | Yale Face Database: 15 identities x 11 conditions = 165 grayscale images (320x243) |
| Conditions | centerlight, glasses, happy, leftlight, noglasses, normal, rightlight, sad, sleepy, surprised, wink |
| Model | SFace (via DeepFace), 128-d embeddings, L2-normalised |
| Preprocessing | Grayscale -> RGB, whole frame passed to the model (`detector_backend="skip"`, `align=False`). No face detection, cropping or alignment. DeepFace resizes to 112x112. |
| Classifier | `SVC(kernel="linear", C=1.0)` |
| Evaluation | 3-fold cross-validation, stratified by identity, seed 42 (`splits.csv`, shared with the ArcFace notebook) |
| Software | See `run_info.json` (TensorFlow, DeepFace and Python versions) |

## Results: 3-fold cross-validation

| Fold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 | 0.9636 | 0.9700 | 0.9611 | 0.9602 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Mean** | **0.9879** | **0.9900** | **0.9870** | **0.9867** |

Precision, recall and F1 are macro-averaged. 2 of 165 images were misclassified:
`subject06.leftlight` (predicted subject14) and `subject07.wink` (predicted subject03).

**Condition-wise accuracy:** 100% for every condition except `leftlight` and `wink` (14/15 = 93.3% each).

**Timing:** SVM training about 0.012 s and prediction about 0.0035 s per fold on average (per-fold values in `metrics.csv`).
Embedding extraction took 18.4 s for 165 images (about 111 ms/image) in the original run. The final notebook adds a warm-up call before timing, so use the value in `summary.csv` after re-running.

## Files

| File | Contents |
|---|---|
| `summary.csv` | Mean accuracy, precision, recall, F1, training time, prediction time and embedding time |
| `metrics.csv` | Per-fold accuracy, precision, recall, F1, training and prediction time |
| `predictions.csv` | Every test prediction (filename, fold, actual, predicted, condition) |
| `classification_report.csv` | Per-identity precision, recall, F1 |
| `confusion_matrix.png` | 15x15 confusion matrix over all folds |
| `variation_accuracy.csv` | Accuracy per condition |
| `cv_fold_metrics.png`, `cv_timing.png`, `cv_variation_accuracy.png` | Graphs: metrics per fold, timing per fold, accuracy by condition |
| `sface_embeddings.npz` | Saved embeddings, labels, conditions, folds, filenames |
| `run_info.json` | Seed, versions and settings of the run |

## Limitations

- Only 15 people and 165 images, so one misclassification moves accuracy by about 0.6 points.
- Images are not detected or aligned. If the ArcFace run uses a different preprocessing pipeline, compare the two with that in mind.
- Every condition appears in training in each fold, so the result measures recognition of known conditions.
- Timings depend on the Colab runtime (T4 GPU) and on the Python and DeepFace overhead per image.

## Reproduce

1. Put `yalefaces.zip` in `Face_Recognition_Project/dataset/` on Google Drive.
2. Open `notebooks/SFace.ipynb` in Colab, select the T4 GPU runtime, and run all cells.
3. To use the team's folds instead of generating them, copy the repo's `splits.csv` to Drive as `shared_splits.csv` and set `USE_SHARED_SPLITS = True`.
