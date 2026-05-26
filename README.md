# Microplastic Detection

Hybrid Convolutional Neural Network (CNN) + Support Vector Machine (SVM) system for binary microplastic classification from holographic microscopy images. The project includes a training notebook, image preprocessing utilities, pre-trained model artifacts, and a Flask web interface for uploading images and viewing predictions.

## Overview

Microplastic detection/classification is the task of identifying whether particles visible in microscope imagery are microplastics or non-microplastic material. In this project, holographic microscopy images are converted into normalized grayscale crops, passed through a CNN for deep feature extraction, and classified with an RBF-kernel SVM.

Microplastic analysis is important because microplastics are persistent pollutants found in water, soil, food chains, and biological systems. Automating image-based classification can help researchers and students evaluate microscopy datasets faster and more consistently than manual inspection alone.

## Key Features

| Feature | Implementation |
| --- | --- |
| CNN feature extraction | Keras CNN trained on `32x32x1` grayscale inputs. The `deep_feat` dense layer outputs 256-dimensional features. |
| SVM classification | Scikit-learn `SVC(kernel="rbf", C=2.0, gamma="scale", probability=True)` trained on CNN deep features. |
| Dataset preprocessing | OpenCV/Pillow preprocessing converts images to grayscale, detects candidate regions, crops, resizes, normalizes, and applies deterministic test-time variants. |
| Training pipeline | `Final_CNN_SVM_hybrid.ipynb` trains the CNN, extracts deep features, trains the SVM, and saves evaluation reports/plots. |
| Evaluation pipeline | Notebook computes accuracy-oriented classification reports, confusion matrices, ROC curves, PR curves, ROC AUC, and average precision. |
| Web inference | Flask app accepts uploaded images and returns CNN+SVM predictions with processed image previews. |

## Methodology

1. Load a holographic microscopy image.
2. Convert the image to grayscale.
3. If the image is larger than `32x32`, detect candidate particle regions using adaptive thresholding and contours.
4. Fall back to sliding-window crops or center crop when no contour is found.
5. Resize each crop to `32x32` using nearest-neighbor interpolation.
6. Normalize pixels to `[0, 1]` and reshape to `(N, 32, 32, 1)`.
7. Apply deterministic inference variants using rotations and flips.
8. Extract 256-dimensional CNN features from the `deep_feat` layer.
9. Classify each feature vector with the RBF SVM.
10. Aggregate the top crop probabilities and return the final binary prediction.

## Tech Stack

| Category | Tools |
| --- | --- |
| Programming language | Python |
| Web framework | Flask, Jinja2, Werkzeug |
| Deep learning | TensorFlow, Keras |
| Machine learning | scikit-learn, joblib, pickle |
| Data processing | NumPy, Pandas, OpenCV, Pillow |
| Visualization/evaluation | Matplotlib, Seaborn |
| Experiment tools | Keras Tuner, tqdm, Jupyter Notebook |
| Frontend | HTML, CSS, vanilla JavaScript |

## Dataset Information

The training notebook expects a Kaggle dataset mounted at:

```text
/kaggle/input/microplastic-dataset-holographic
```

Notebook paths:

```text
microplastic-dataset-holographic/
+-- Augmented-20251114T094002Z-1-001/
|   +-- Augmented/
|       +-- <image files referenced by aug_gt.csv>
+-- aug_gt.csv
```

Dataset details used by the code:

| Item | Description |
| --- | --- |
| Source | Kaggle input directory named `microplastic-dataset-holographic` |
| Labels file | `aug_gt.csv` |
| Image root | `Augmented-20251114T094002Z-1-001/Augmented` |
| Label columns | `filename`, `classes` |
| Classes | Binary integer labels. The inference code treats class `1` as microplastic and class `0` as non-microplastic. |
| Input format | Image files loaded with Pillow, converted to grayscale, resized to `32x32`, normalized, and shaped as `32x32x1`. |

The dataset itself is not included in this repository.

## Project Architecture

### Data Flow

```mermaid
flowchart LR
    A[Holographic image] --> B[Grayscale conversion]
    B --> C{Image size}
    C -->|32x32 or smaller| D[Resize / prepare single crop]
    C -->|larger than 32x32| E[Adaptive threshold + contour crops]
    E --> F{Crops found?}
    F -->|yes| G[Crop candidate regions]
    F -->|no| H[Sliding-window or center crop fallback]
    D --> I[Normalize to 0-1]
    G --> I
    H --> I
    I --> J[Rotations and flips]
    J --> K[CNN feature extractor: deep_feat]
    K --> L[RBF SVM classifier]
    L --> M[Aggregate top probabilities]
    M --> N[Final prediction]
```

### CNN + SVM Pipeline

```mermaid
flowchart TD
    A[32x32x1 crop batch] --> B[CNN convolution blocks]
    B --> C[Global average pooling]
    C --> D[Dense layer: deep_feat, 256 features]
    D --> E[SVM with RBF kernel]
    E --> F[Microplastic / Non-Microplastic]
```

CNN architecture used in the notebook:

| Stage | Details |
| --- | --- |
| Input | `32x32x1` grayscale image |
| Augmentation | Random flip, rotation, zoom, translation, contrast during training |
| Convolution blocks | 32, 64, 128, and 256 filter blocks with BatchNorm, ReLU, MaxPooling, Dropout |
| Feature layer | `Dense(256, name="deep_feat")` |
| CNN output | `Dense(1, activation="sigmoid", name="out")` |
| Hybrid classifier | SVM trained on `deep_feat` vectors |

## Folder Structure

```text
MicroplasticDetection/
+-- app.py                         # Flask app setup and blueprint registration
+-- routes.py                      # Upload, preprocessing, inference, and result routes
+-- preprocessing.py               # Image preprocessing, crop detection, resizing, augmentation
+-- predictor.py                   # Alternate prediction helper using CNN and SVM artifacts
+-- Final_CNN_SVM_hybrid.ipynb     # CNN training, feature extraction, SVM training, evaluation
+-- requirements.txt               # Python dependencies for the app and ML stack
+-- pyproject.toml                 # Minimal project metadata
+-- model/
|   +-- best_cnn.keras             # CNN model used by the Flask app
|   +-- best_cnn2.keras            # Additional saved CNN artifact
|   +-- best_cnn64.keras           # Additional saved CNN artifact
|   +-- svm_rbf.pkl                # SVM model used by the Flask app
|   +-- svm_rbf2.pkl               # Additional saved SVM artifact
|   +-- svm_rbf64.pkl              # Additional saved SVM artifact
+-- static/
|   +-- style.css                  # Web UI styles
|   +-- images/
|       +-- image3.png             # Architecture image used by the UI
+-- templates/
|   +-- layout.html                # Base page template
|   +-- index.html                 # Upload page
|   +-- result.html                # Prediction result page
|   +-- architecture.html          # Architecture overview page
+-- replit.md                      # Replit/project notes
```

## Installation

Python 3.11 is recommended because the project metadata specifies `requires-python = ">=3.11"`.

```bash
git clone <repository-url>
cd MicroplasticDetection
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

Optional environment variable:

```bash
SESSION_SECRET=change-this-secret
```

The Flask app creates the upload directory automatically:

```text
static/uploads/
```

The app uses CPU inference by default because `app.py` sets:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = ""
```

## Running the Web App

```bash
python app.py
```

Open:

```text
http://localhost:5000
```

Available routes:

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Upload page |
| `/architecture` | GET | Architecture overview |
| `/predict` | POST | Upload image and run prediction |

Supported upload extensions:

```text
png, jpg, jpeg, bmp, gif, webp
```

Maximum upload size: `16 MB`.

## Training Instructions

Training is performed in `Final_CNN_SVM_hybrid.ipynb`.

1. Upload or mount the Kaggle dataset at `/kaggle/input/microplastic-dataset-holographic`.
2. Confirm the notebook can find:

```text
Augmented-20251114T094002Z-1-001/Augmented
aug_gt.csv
```

3. Run the notebook cells in order.
4. The notebook:

```text
loads aug_gt.csv
splits data into train/validation/test sets with stratification
trains a tuned CNN
saves best_cnn.keras
extracts deep_feat features
trains svm_rbf.pkl
generates evaluation plots and CSV reports
```

Default notebook settings:

| Setting | Value |
| --- | --- |
| Image size | `32x32` |
| Batch size | `25` |
| Tuner trials | `10` |
| Tuner epochs | `10` |
| Final CNN epochs | `100` |
| Random seed | `42` |
| CNN optimizer | AdamW |
| CNN loss | Binary cross-entropy |
| SVM kernel | RBF |

## Testing and Evaluation

The notebook evaluates both validation and test splits after SVM training. It saves:

```text
classification_report_val.csv
classification_report_test.csv
confusion_val.png
confusion_test.png
roc_val.png
roc_test.png
pr_val.png
pr_test.png
accuracy_curve.png
loss_curve.png
cnn_training_history.csv
```

There is currently no automated unit/integration test suite in the repository.

## Performance Metrics

The evaluation code computes:

| Metric | Purpose |
| --- | --- |
| Accuracy | Overall proportion of correct predictions |
| Precision | Fraction of predicted positives that are correct |
| Recall | Fraction of actual positives detected |
| F1 score | Harmonic mean of precision and recall |
| Confusion matrix | Counts of true/false positives and negatives |
| ROC AUC | Ranking quality across decision thresholds |
| PR average precision | Precision-recall quality, useful for imbalanced data |

## Results

The web architecture page reports:

| Split | Accuracy |
| --- | ---: |
| Validation | 75.81% |
| Test | 74.34% |

The detailed classification reports and plots are generated by the notebook but are not committed in the current repository snapshot.

## Limitations

| Limitation | Impact |
| --- | --- |
| Dataset not included | Users must obtain and mount the Kaggle dataset separately before retraining. |
| Dataset URL not encoded in code | The notebook only contains the Kaggle input directory name, not a public download link. |
| Binary label mapping is implicit | Inference treats class `1` as microplastic and class `0` as non-microplastic; this should be verified against the dataset documentation. |
| Preprocessing parameters are heuristic | Contour area, crop margins, top-probability aggregation, and crop limits may need tuning for new microscopes or datasets. |
| Inference aggregation text mismatch | `routes.py` averages the top 50% probabilities, while result labels mention "Top 35%". |
| No automated tests | Changes to preprocessing or inference should be manually validated. |
| No production cleanup | Uploaded files are stored in `static/uploads/` and no cleanup job is implemented. |
| Development server | `python app.py` runs Flask's development server, not a production WSGI server. |

## Future Improvements

- Add a public dataset link and dataset preparation script.
- Commit generated evaluation reports or add a reproducible `results/` directory.
- Add automated tests for preprocessing, model loading, and prediction routes.
- Make label names configurable instead of relying on implicit `0`/`1` semantics.
- Fix the top-probability aggregation label to match the actual code.
- Add batch upload and CSV export for research workflows.
- Add model/version metadata for each `.keras` and `.pkl` artifact.
- Add a production deployment setup with Gunicorn or another WSGI server.
- Add upload cleanup or result history storage.

## Contributors

Maintained by the repository owner. Contributions, issues, and pull requests are welcome, especially for dataset documentation, reproducibility, evaluation reporting, and deployment improvements.
