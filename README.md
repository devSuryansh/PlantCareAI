# PlantCare AI: Advanced Plant Disease Detection Using Transfer Learning

PlantCare AI is a production-ready deep learning project for detecting plant diseases from leaf images using transfer learning with MobileNetV2.

It includes:
- reproducible dataset preparation and training pipelines
- robust model evaluation with confusion matrix and per-class metrics
- REST API inference endpoint
- browser-based upload interface
- Docker deployment support

## Architecture

```text
Image Input
  -> Image Preprocessing
  -> Dataset Split
  -> MobileNetV2 Transfer Learning
  -> Training + Validation
  -> Evaluation + Metrics
  -> Saved Model
  -> Flask API
  -> Web UI / External Integration
  -> Prediction Results
```

## Project Structure

```text
PlantCare-AI/
├── dataset/
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── preprocessing.py
│   ├── dataset_loader.py
│   ├── train.py
│   ├── model.py
│   ├── evaluate.py
│   └── predict.py
├── api/
│   └── app.py
├── web/
│   ├── templates/
│   │   └── index.html
│   └── static/
├── models/
│   └── plant_disease_model.h5
├── config/
│   └── config.yaml
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Dataset

Target dataset: New Plant Diseases Dataset (PlantVillage), approximately 87,000 images and 38 classes.

Expected split directory:

```text
dataset/
  train/
  validation/
  test/
```

### Prepare Splits (70/15/15)

If your downloaded dataset is in class-folders under `dataset/raw/`, run:

```bash
python -m src.preprocessing --raw_dir dataset/raw --output_dir dataset --train 0.70 --val 0.15 --test 0.15 --seed 42
```

## Model

Backbone: MobileNetV2 (ImageNet weights, no top)

Classifier head:
- GlobalAveragePooling2D
- Dense(512, ReLU)
- Dropout(0.5)
- Dense(38, Softmax)

Training uses:
- Adam optimizer
- categorical crossentropy loss
- accuracy metric
- EarlyStopping
- ModelCheckpoint
- ReduceLROnPlateau

## Local Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Training

```bash
python src/train.py
```

Outputs:
- `models/plant_disease_model.h5`
- `models/best_plant_disease_model.h5`
- `artifacts/training_history.csv`
- `artifacts/training_curves.png`
- `artifacts/class_indices.json`

## Evaluation

```bash
python src/evaluate.py
```

Outputs:
- `artifacts/evaluation_metrics.json`
- `artifacts/classification_report.json`
- `artifacts/confusion_matrix.png`

Reported metrics include:
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1 score (weighted)

## Single Image Prediction

```bash
python src/predict.py --image path/to/leaf.jpg
```

## Flask API

Run API server:

```bash
python api/app.py
```

### Endpoint

`POST /predict`

Request:
- `multipart/form-data`
- key: `image`

Response example:

```json
{
  "plant": "Tomato",
  "disease": "Late blight",
  "predicted_class": "Tomato___Late_blight",
  "confidence": 0.963214
}
```

Health check:
- `GET /health`

Web UI:
- open `http://localhost:5000/`
- upload an image and view predicted disease and confidence

## Tests

```bash
pytest -q
```

## Docker Deployment

Build:

```bash
docker build -t plantcare-ai .
```

Run:

```bash
docker run -p 5000:5000 plantcare-ai
```

## Performance Goals

- target accuracy: 90%+
- target inference latency: < 1 second on CPU for a single image

These outcomes depend on data quality, hardware, and training duration.

## Production Notes

- Keep the trained model file in `models/` for inference.
- For production serving, consider `gunicorn`:

```bash
gunicorn --bind 0.0.0.0:5000 api.app:create_app
```

- Add model/version registry and CI pipelines for full MLOps deployment.
