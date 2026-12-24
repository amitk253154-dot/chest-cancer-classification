


import base64
import binascii
from io import BytesIO
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, render_template, request
from PIL import Image

from cnnClassifier.pipeline.prediction import PredictionPipeline


# Project directories
BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "artifacts" / "prediction"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_PATH = UPLOAD_DIR / "inputImage.jpg"

MAX_IMAGE_SIZE = 10 * 1024 * 1024


# Flask application
app = Flask(__name__)

# Base64 increases request size, so allow some extra space.
app.config["MAX_CONTENT_LENGTH"] = 14 * 1024 * 1024

prediction_lock = Lock()


# Initialize prediction pipeline
classifier = PredictionPipeline(str(IMAGE_PATH))


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not data or not data.get("image"):
            return jsonify({
                "success": False,
                "error": "Please upload an image."
            }), 400

        image_data = data["image"]

        # Remove Base64 prefix if supplied.
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        # Decode Base64.
        try:
            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )
        except (binascii.Error, ValueError):
            return jsonify({
                "success": False,
                "error": "Invalid image data."
            }), 400

        if len(image_bytes) > MAX_IMAGE_SIZE:
            return jsonify({
                "success": False,
                "error": "Image size must be less than 10 MB."
            }), 413

        # Validate image content.
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.verify()
        except Exception:
            return jsonify({
                "success": False,
                "error": "Uploaded file is not a valid image."
            }), 400

        # Save image and run prediction.
        with prediction_lock:

            IMAGE_PATH.write_bytes(image_bytes)

            result = classifier.predict()

        # Extract predicted class.
        if isinstance(result, list) and result:
            prediction = result[0].get("image")

        elif isinstance(result, dict):
            prediction = result.get("image")

        else:
            prediction = None

        if not prediction:
            raise ValueError("No prediction returned by the model.")

        return jsonify({
            "success": True,
            "prediction": prediction
        }), 200

    except Exception:

        app.logger.exception("Prediction error")

        return jsonify({
            "success": False,
            "error": "Prediction failed. Check the server logs."
        }), 500


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Image size must be less than 10 MB."
    }), 413


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=8080,
        debug=False
    )
