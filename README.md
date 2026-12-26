# Alzheimer Detection

A machine learning project exploring early-stage Alzheimer's detection from brain MRI images. The notebooks compare a convolutional neural network (CNN), logistic regression, and a support vector machine (SVM) across four dementia severity classes.

## Getting started

**Prerequisites:** Git and Python 3.11 (recommended). The project runs on CPU; a GPU is optional for CNN training. The complete dataset is included in the repository (~1.4 GB), and training can require substantial RAM and processing time, particularly for PCA and SVM.

Clone the repository:

```bash
git clone https://github.com/etan630/Alzheimer-Detection.git
cd Alzheimer-Detection
```

Create and activate a virtual environment:

**macOS/Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, with Conda installed, run the following from the repository root instead of creating a virtual environment:

```bash
conda env create -f environment.yml
conda activate alzheimers_project
```

No API keys, credentials, or `.env` file are required.

The project uses TensorFlow 2.17.0. The previous native Windows CUDA/TensorFlow 2.10 setup is not compatible with this dependency set; use CPU or a supported GPU environment.

## Running the models

From the repository root, start JupyterLab:

```bash
cd notebooks
jupyter lab
```

Open the notebook for the model you want to train, select the Python 3 kernel for the environment you just created, and choose **Run > Run All Cells**. Each notebook is independent.

| Notebook | Description |
| --- | --- |
| `1_CNN.ipynb` | Trains and evaluates a convolutional neural network; saves `notebooks/cnn.keras`. |
| `2_Logistic_Regression_Balanced.ipynb` | Logistic regression with PCA and a downsampled non-demented class. |
| `2_Logistic_Regression_Imbalanced.ipynb` | Logistic regression with PCA on the original class distribution. |
| `3_SVM.ipynb` | Trains a linear SVM with PCA and undersampling; saves `models/linear_svc_pipeline_pca_undersampled.joblib`. |

The notebooks report evaluation metrics and generate plots. Trained model files are generated locally and are not included in the repository.

### Dataset

The `Data/` directory contains MRI images grouped by class. Keep the existing folder names and capitalization:

```text
Data/
├── Mild Dementia/
├── Moderate Dementia/
├── Non Demented/
└── Very mild Dementia/
```

`notebooks/preprocessing.py` handles class labels and image loading; `notebooks/preprocessing_svm.py` handles the stratified train/validation/test split used by the CNN and SVM.

### Grad-CAM visualization

After running the CNN notebook, return to the repository root and generate a heatmap for a sample MRI:

```bash
python notebooks/testmodel.py
```

To use a different image or save the visualization:

```bash
python notebooks/testmodel.py "Data/Very mild Dementia/OAS1_0003_MR1_mpr-3_158.jpg" --output gradcam.png
```

Use `--model PATH` to load a different compatible CNN model.

## Testing

From the repository root:

```bash
python -m unittest discover -s tests -v
```

These tests cover dataset discovery, image preprocessing, data splitting, notebook syntax, and Grad-CAM. Full model evaluation runs inside the notebooks; there is no separate build step.
