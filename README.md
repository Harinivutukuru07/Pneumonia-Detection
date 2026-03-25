# Pneumonia Detection from Chest X-Rays

This project uses a deep learning model to classify chest X-ray images as:

- Normal
- Pneumonia

It includes:

- Model training script
- Model evaluation script
- Single image prediction script
- Streamlit web interface with Grad-CAM visualization

## Project Structure

```text
pneumonia detection/
|-- README.md
|-- .gitignore
|-- pneumonia_model.h5                # ignored by git
|-- xray/
|   |-- Interface.py                  # Streamlit app
|   |-- gradcam.py
|   |-- predict.py
|   |-- test_model.py
|   |-- train.py
|   |-- pneumonia_model.h5            # ignored by git
|   |-- train/
|   |   |-- Normal/
|   |   `-- Pneumonia/
|   |-- val/
|   |   |-- Normal/
|   |   `-- Pneumonia/
|   `-- test/
|       |-- Normal/
|       `-- Pneumonia/
```

## Requirements

- Python 3.9+
- pip

Install dependencies:

```powershell
pip install tensorflow streamlit numpy opencv-python pillow
```

## Run Training

From the project root:

```powershell
cd xray
python train.py
```

This trains a MobileNetV2-based classifier and saves `pneumonia_model.h5`.

## Evaluate on Test Set

```powershell
cd xray
python test_model.py
```

## Predict a Single Image

```powershell
cd xray
python predict.py path\to\image.jpg
```

## Run Streamlit Interface

```powershell
cd xray
streamlit run Interface.py
```

Open the local URL shown in terminal (usually `http://localhost:8501`).

## Notes

- Large model files (`*.h5`) are excluded using `.gitignore`.
- Keep dataset folder names exactly as used in scripts:
  - `Normal`
  - `Pneumonia`

## Author

Created for chest X-ray pneumonia detection workflow using TensorFlow and Streamlit.