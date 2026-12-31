import argparse
from pathlib import Path

import torch
from flask import Flask, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from classifier.model import DEFAULT_WEIGHTS, load_model
from classifier.predict import MAX_BYTES, InvalidImage, predict


def create_app(model: torch.nn.Module) -> Flask:
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_BYTES,
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    )

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.method == "POST":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return render_template("index.html", max_bytes=MAX_BYTES)

    @app.post("/predict")
    def classify():
        if request.mimetype not in {
            "image/jpeg",
            "image/png",
            "image/webp",
            "application/octet-stream",
        }:
            return {"error": "Use a JPEG, PNG or WebP image."}, 415
        try:
            return predict(model, request.get_data(cache=False))
        except InvalidImage as error:
            return {"error": str(error)}, 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return {"error": "Choose an image up to 10 MB."}, 413

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local photo classifier.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        model = load_model(args.weights)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    app = create_app(model)
    app.run(host="127.0.0.1", port=args.port, threaded=False, debug=False)


if __name__ == "__main__":
    main()
