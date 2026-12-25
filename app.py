"""
Flask backend. The page sends the image and a list of steps, the server runs
them one after the other and returns the result as a PNG.

Run:  python app.py     then open http://127.0.0.1:5000
"""
import base64
import io
import json

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

import filters as f

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024   # 20 MB upload limit

MAX_SIDE = 900   # large photos are resized so the filters stay fast


def number(params, name, default, low, high):
    """Read a slider value and keep it inside the allowed range."""
    value = float(params.get(name, default))
    return min(max(value, low), high)


def odd_size(params, default=3):
    size = int(number(params, "size", default, 3, 9))
    return size if size % 2 == 1 else size + 1


# The user picks a goal; this table decides which algorithm runs.
OPERATIONS = {
    "grayscale":   lambda img, p: f.to_grayscale(img),
    "binary":      lambda img, p: f.threshold(img, number(p, "t", 128, 0, 255)),
    "brightness":  lambda img, p: f.adjust_brightness(img, number(p, "bias", 40, -150, 150)),
    "stretch":     lambda img, p: f.contrast_stretching(img),
    "equalize":    lambda img, p: f.histogram_equalization(img),
    "fix_dark":    lambda img, p: f.gamma_correction(img, number(p, "gamma", 0.5, 0.1, 1)),
    "fix_bright":  lambda img, p: f.gamma_correction(img, number(p, "gamma", 1.8, 1, 4)),
    "denoise_sp":  lambda img, p: f.median_filter(img, odd_size(p)),
    "denoise_avg": lambda img, p: f.average_filter(img, odd_size(p)),
    "blur_box":    lambda img, p: f.average_filter(img, odd_size(p, 5)),
    "blur_gauss":  lambda img, p: f.gaussian_lowpass_filter(img, number(p, "d0", 40, 5, 200)),
    "blur_butter": lambda img, p: f.butterworth_lowpass_filter(img, number(p, "d0", 40, 5, 200)),
    "edges_sobel": lambda img, p: f.sobel_edges(img),
    "edges_lap":   lambda img, p: f.laplacian_edges(img),
    "sharpen":     lambda img, p: f.butterworth_sharpening(
        img, number(p, "d0", 30, 5, 200), number(p, "amount", 1.0, 0.1, 3)),
    "ideal_lp":    lambda img, p: f.ideal_lowpass_filter(img, number(p, "d0", 40, 5, 200)),
    "ideal_hp":    lambda img, p: f.ideal_highpass_filter(img, number(p, "d0", 30, 5, 200)),
    "gauss_lp":    lambda img, p: f.gaussian_lowpass_filter(img, number(p, "d0", 40, 5, 200)),
    "gauss_hp":    lambda img, p: f.gaussian_highpass_filter(img, number(p, "d0", 30, 5, 200)),
    "seg_edges":   lambda img, p: f.edge_segmentation(img, number(p, "t", 80, 10, 300)),
    "seg_knn":     lambda img, p: f.knn_segmentation(
        img, p.get("samples", []), int(number(p, "k", 3, 1, 15))),
}


def read_image():
    """Uploaded file -> NumPy array (grayscale or RGB)."""
    file = request.files.get("image")
    if file is None:
        raise ValueError("Please choose an image first.")
    try:
        picture = Image.open(file.stream)
        if picture.format not in ("JPEG", "PNG"):
            raise ValueError("Only JPG and PNG images are supported.")
        picture = ImageOps.exif_transpose(picture)     # fix rotated phone photos
    except (OSError, Image.DecompressionBombError):
        raise ValueError("This file is not a valid image.")

    if picture.mode in ("RGBA", "LA", "P"):            # transparent -> white
        picture = picture.convert("RGBA")
        white = Image.new("RGBA", picture.size, (255, 255, 255, 255))
        picture = Image.alpha_composite(white, picture).convert("RGB")
    elif picture.mode.startswith("I"):                 # 16-bit grayscale
        picture = Image.fromarray((np.array(picture) / 257).astype(np.uint8))
    elif picture.mode != "L":
        picture = picture.convert("RGB")

    picture.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.array(picture)


def image_response(img):
    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return jsonify(
        image="data:image/png;base64," + data,
        width=img.shape[1],
        height=img.shape[0],
        mode="Grayscale" if img.ndim == 2 else "RGB",
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        img = read_image()
        steps = json.loads(request.form.get("steps", "[]"))
        if not steps:
            raise ValueError("Choose a filter first.")
        for step in steps:
            if step.get("op") not in OPERATIONS:
                raise ValueError("Unknown operation.")
            img = OPERATIONS[step["op"]](img, step.get("params", {}))
        return image_response(img)
    except ValueError as error:
        return jsonify(error=str(error)), 400


@app.route("/noise", methods=["POST"])
def noise():
    try:
        img = read_image()
        if request.form.get("type") == "gaussian":
            return image_response(f.add_gaussian_noise(img))
        return image_response(f.add_salt_pepper_noise(img))
    except ValueError as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(debug=False)
