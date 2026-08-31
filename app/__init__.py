from flask import Flask
from .config import Config
from .routes import main_bp
from .services.predictor import PredictionService
from .services.storage import StorageService

def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    app.extensions["predictor"] = PredictionService(app.config)
    app.extensions["storage"] = StorageService(app.config)

    app.register_blueprint(main_bp)

    @app.context_processor
    def inject_global_values():
        return {
            "app_name": "SmokerDetect AI",
            "student_name": "Harika Mandati",
            "demo_mode": app.config.get("DEMO_MODE", True),
        }

    return app
