# Deepfake Detection Web Application

Production-style modular Django + OpenCV + PyTorch project for deepfake detection on images and videos.

## Architecture

User -> Django Web Interface -> OpenCV Input Processing -> OpenCV/Torchvision Preprocessing -> CNN Model (PyTorch) -> Result Display -> SQLite Storage

## Project Structure

- `deepfake_web/` Django project config
- `detector/` web app, routes, views, models, services
- `ml/` model definition + training/evaluation pipeline
- `templates/` HTML pages
- `static/` CSS/JS assets
- `dataset/` train/val/test structure

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

## Routes

- `/` Home
- `/upload/` Upload page
- `/detect/` Detection endpoint
- `/result/` Last prediction result
- `/history/` Prediction history
- `/admin/` Django admin dashboard

## Dataset Layout

```text
dataset/
  train/
    real/
    fake/
  val/
    real/
    fake/
  test/
    real/
    fake/
```

## Train

```bash
python -m ml.train --dataset_root dataset --epochs 10 --batch_size 32 --lr 0.001 --model_out deepfake_model.pth --arch efficientnet_b0
```

## Validate Dataset (recommended before training)

```bash
python -m ml.validate_dataset --dataset_root dataset
```

## Test

```bash
python -m ml.test --dataset_root dataset --model_path deepfake_model.pth --batch_size 32 --arch efficientnet_b0
```

## Evaluate

```bash
python -m ml.evaluate --dataset_root dataset --model_path deepfake_model.pth --batch_size 32 --arch efficientnet_b0 --out_dir artifacts
```

Generates:
- `artifacts/accuracy_graph.png`
- `artifacts/loss_graph.png`
- `artifacts/confusion_matrix.png`
- `artifacts/metrics_report.txt` (precision, recall, F1 score)
