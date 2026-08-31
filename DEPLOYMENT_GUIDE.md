# Render Deployment Guide

Create a GitHub repository and upload the extracted project. Do not upload `.env`, Kaggle credentials or database passwords.

In Render choose **New → Blueprint**, select the GitHub repository and apply the service configuration from `render.yaml`. Add `MONGODB_URI` in the Render environment settings.

After deployment, open `/health`. A healthy deployment returns JSON containing `"status": "healthy"`.

Then test the dashboard, image page, bio-signal page, batch page and history page. If MongoDB is configured, the dashboard should report `MONGODB` as the storage backend.

For final dissertation demonstration, train the validated models, place the artefacts in `app/models`, set `DEMO_MODE=false`, redeploy and verify the model-status page.
