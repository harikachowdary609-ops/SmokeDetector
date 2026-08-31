import csv
import io
import uuid
from pathlib import Path

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
)
from werkzeug.utils import secure_filename

main_bp = Blueprint("main", __name__)

def services():
    return current_app.extensions["predictor"], current_app.extensions["storage"]

def allowed_file(filename, extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions

@main_bp.route("/")
def dashboard():
    predictor, storage = services()
    return render_template(
        "dashboard.html",
        stats=storage.stats(),
        recent=storage.recent(8),
        model_status=predictor.status(),
    )

@main_bp.route("/predict/image", methods=["GET", "POST"])
def image_prediction():
    result = None
    uploaded_name = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or not file.filename:
            flash("Please choose an image before submitting.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename, current_app.config["ALLOWED_IMAGE_EXTENSIONS"]):
            flash("Supported image formats are PNG, JPG, JPEG and WEBP.", "danger")
            return redirect(request.url)

        safe_name = secure_filename(file.filename)
        suffix = Path(safe_name).suffix.lower()
        upload_path = Path(current_app.config["UPLOAD_FOLDER"]) / f"{uuid.uuid4().hex}{suffix}"
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        file.save(upload_path)

        try:
            predictor, storage = services()
            result = predictor.predict_image(upload_path)
            uploaded_name = safe_name
            storage.save("image", result, {"filename": safe_name})
        except Exception as exc:
            flash(str(exc), "danger")
        finally:
            upload_path.unlink(missing_ok=True)

    return render_template(
        "image.html",
        result=result,
        uploaded_name=uploaded_name,
    )

@main_bp.route("/predict/biosignal", methods=["GET", "POST"])
def bio_prediction():
    predictor, storage = services()

    values = {
        feature["name"]: feature.get("default", "")
        for feature in predictor.bio_schema["features"]
    }
    result = None

    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            record = predictor.parse_bio_form(request.form)
            result = predictor.predict_biosignal(record)
            storage.save("biosignal", result, {"features": record})
        except Exception as exc:
            flash(str(exc), "danger")

    return render_template(
        "bio.html",
        schema=predictor.bio_schema,
        result=result,
        values=values,
    )

@main_bp.route("/batch", methods=["GET", "POST"])
def batch():
    preview = None
    token = None

    if request.method == "POST":
        file = request.files.get("csv_file")

        if not file or not file.filename:
            flash("Please choose a CSV file.", "danger")
            return redirect(request.url)

        if not allowed_file(file.filename, current_app.config["ALLOWED_CSV_EXTENSIONS"]):
            flash("Only CSV files are supported.", "danger")
            return redirect(request.url)

        upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)

        source_path = upload_dir / f"{uuid.uuid4().hex}.csv"
        output_path = upload_dir / f"result_{uuid.uuid4().hex}.csv"
        file.save(source_path)

        try:
            predictor, storage = services()
            result_frame = predictor.batch_predict_bio(source_path)
            result_frame.to_csv(output_path, index=False)

            preview = result_frame.head(15).to_dict(orient="records")
            token = output_path.name

            # Store only batch summary instead of full source health records.
            smoking_count = int((result_frame["prediction"] == "Smoking").sum())
            not_smoking_count = int((result_frame["prediction"] == "Not Smoking").sum())

            summary_result = {
                "prediction": "Batch Complete",
                "smoking_probability": 0.0,
                "confidence": 1.0,
                "model_source": "batch-processing",
            }
            storage.save(
                "batch",
                summary_result,
                {
                    "source_file": secure_filename(file.filename),
                    "rows": int(len(result_frame)),
                    "smoking_predictions": smoking_count,
                    "not_smoking_predictions": not_smoking_count,
                },
            )
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            flash(str(exc), "danger")
        finally:
            source_path.unlink(missing_ok=True)

    return render_template("batch.html", preview=preview, token=token)

@main_bp.route("/batch/download/<token>")
def batch_download(token):
    safe_token = secure_filename(token)
    path = Path(current_app.config["UPLOAD_FOLDER"]) / safe_token

    if not path.exists() or not safe_token.startswith("result_"):
        return jsonify({"error": "Result file not found."}), 404

    return send_file(
        path,
        as_attachment=True,
        download_name="smoker_detection_batch_results.csv",
        mimetype="text/csv",
    )

@main_bp.route("/history")
def history():
    _, storage = services()
    return render_template(
        "history.html",
        rows=storage.recent(250),
        stats=storage.stats(),
    )

@main_bp.route("/history/export")
def history_export():
    _, storage = services()
    rows = storage.recent(5000)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "created_at",
        "prediction_type",
        "prediction",
        "smoking_probability",
        "confidence",
        "model_source",
    ])

    for row in rows:
        writer.writerow([
            row.get("created_at"),
            row.get("prediction_type"),
            row.get("prediction"),
            row.get("smoking_probability"),
            row.get("confidence"),
            row.get("model_source"),
        ])

    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )

@main_bp.route("/about")
def about():
    predictor, storage = services()
    return render_template(
        "about.html",
        model_status=predictor.status(),
        storage_backend=storage.backend,
    )

@main_bp.route("/api/v1/status")
def api_status():
    predictor, storage = services()
    return jsonify({
        "service": "ok",
        "models": predictor.status(),
        "storage": storage.backend,
    })

@main_bp.route("/api/v1/predict/biosignal", methods=["POST"])
def api_bio_prediction():
    payload = request.get_json(silent=True) or {}
    predictor, storage = services()

    try:
        record = {}
        for feature in predictor.bio_schema["features"]:
            name = feature["name"]
            if name not in payload:
                return jsonify({"error": f"Missing field: {name}"}), 400
            record[name] = float(payload[name])

        result = predictor.predict_biosignal(record)
        storage.save("biosignal", result, {"api_request": True})
        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@main_bp.route("/health")
def health():
    predictor, storage = services()
    return jsonify({
        "status": "healthy",
        "student": "Harika Mandati",
        "storage": storage.backend,
        "image_model": predictor.image_model is not None,
        "bio_model": predictor.bio_model is not None,
        "demo_mode": predictor.demo_mode,
    })

@main_bp.app_errorhandler(413)
def too_large(_error):
    return render_template(
        "error.html",
        title="File too large",
        message="The uploaded file exceeded the configured file-size limit.",
    ), 413

@main_bp.app_errorhandler(404)
def not_found(_error):
    return render_template(
        "error.html",
        title="Page not found",
        message="The requested page does not exist.",
    ), 404
