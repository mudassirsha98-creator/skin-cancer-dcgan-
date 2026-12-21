# Skin Cancer Detection (CNN) and Lesion Generation (cGAN)

Educational project only. This is not a medical device and does not give a diagnosis.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app that classifies a lesion image as benign or malignant |
| `skin_cancer_cnn.keras` | Trained CNN |
| `requirements.txt` | Python packages for the app |
| `cgan_ph2.ipynb` / `cgan_ph2.py` | Conditional GAN that generates benign or malignant lesion images |

## Run the app
    pip install -r requirements.txt
    streamlit run app.py

## Datasets
- CNN: *Skin Cancer: Malignant vs. Benign* (Kaggle).
- cGAN: PH² (200 dermoscopic images: 80 common nevi, 80 atypical nevi, 40 melanomas). Both kinds of nevi are treated as benign.

The PH² data is not included here. Download it from https://www.fc.up.pt/addi/ph2%20database.html

## Train the cGAN (Google Colab)
1. Open `cgan_ph2.ipynb` and select a T4 GPU.
2. Upload `images.zip` and `PH2_dataset.xlsx`.
3. Run all cells.

## Limitations
PH² is very small, so generated images may be blurry, repetitive or close copies of training images. The CNN has had no external validation.

## Citation
T. Mendonça, P. M. Ferreira, J. S. Marques, A. R. S. Marcal, J. Rozeira, "PH² - A dermoscopic image database for research and benchmarking", IEEE EMBC, 2013.
