# SmokerDetect AI — Harika Mandati

A submission-ready Flask research application for the MSc project **Deep Learning Based Smoker Detection**.

The website is designed to feel like a real cloud application rather than a basic coursework form. It contains a responsive blue-and-white dashboard, separate image and bio-signal workflows, batch prediction, audit history, model-status reporting, MongoDB Atlas support, SQLite fallback and Render deployment configuration.

## 1. Main features

The application includes a professional dashboard, image prediction, structured bio-signal prediction, CSV batch processing, prediction confidence, prediction history, history export, model status, an ethics page, JSON status API and Render health endpoint.

The image and bio-signal pathways are deliberately kept separate because the two public datasets do not contain paired participant observations.

## 2. Run locally on Windows PowerShell

From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
flask --app wsgi run --debug
```

Open:

```text
http://127.0.0.1:5000
```

## 3. Automatic dataset download

```powershell
python scripts/download_datasets.py
```

Kaggle may request authentication depending on account and dataset access.

## 4. Train the image model

After downloading the image dataset:

```powershell
python scripts/train_image_model.py --data datasets/images
```

The model is saved to:

```text
app/models/image_model.joblib
```

## 5. Train the bio-signal model

Find the downloaded smoking/drinking CSV and run:

```powershell
python scripts/train_bio_model.py --csv datasets/biosignals/smoking_driking_dataset_Ver01.csv
```

This generates:

```text
app/models/bio_model.joblib
app/models/bio_schema.json
```

## 6. Demo mode vs final trained mode

The supplied `.env.example` starts with:

```env
DEMO_MODE=true
```

This allows the complete website and deployment workflow to run before trained model files are installed.

After the validated models are trained, change to:

```env
DEMO_MODE=false
```

Demo fallback predictions are for interface testing only. They must not be presented as dissertation experimental results.

## 7. MongoDB Atlas

Set the MongoDB URI in `.env` locally or in Render environment variables:

```env
MONGODB_URI=mongodb+srv://USERNAME:PASSWORD@CLUSTER.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB=smoker_detection
```

If MongoDB is unavailable locally, the application uses SQLite automatically.

## 8. Render deployment

Push the project to GitHub and create a Render **Blueprint** using the included `render.yaml`.

The production start command is:

```text
gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

The health-check route is:

```text
/health
```

Add `MONGODB_URI` as a secret environment variable in Render.

## 9. Application routes

`/` provides the research dashboard. `/predict/image` provides image analysis. `/predict/biosignal` provides structured prediction. `/batch` provides CSV batch processing. `/history` provides the prediction audit trail. `/about` documents model status and responsible-use limits. `/health` provides the Render health check. `/api/v1/status` exposes model and storage status as JSON.

## 10. Submission note

This code package is authored for **Harika Mandati** and is structured so that the research model-training process remains separate from the deployed inference service. This allows the final validated model to be replaced without rebuilding the whole user interface.
