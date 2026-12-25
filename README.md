# Image Lab: Image Processing Web Application

Upload a JPG or PNG image (RGB or grayscale), choose what you want, and compare
the original with the result. All filters are written with NumPy and loops;
Pillow is used only to read and save image files.

## Install and run

You need Python 3.9 or newer.

Windows:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Linux / macOS:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.

## How to use

1. Choose an image (or drag it onto the upload box).
2. Pick a tool on the left and adjust its sliders on the right.
3. Click **Apply**, then **Download result**. Use *Compare slider* to see before and after on top of each other.

- **Several filters in a row:** choose a filter, click *Add as step and
  continue*, choose the next one, then *Apply*.
- **Test noise removal:** under *Test with noise*, click *Salt & pepper* or *Grain* first.
- **Group by color (KNN):** pick a class, click that color on the original
  image, repeat for at least one more class, then *Apply*.

## Project structure

| File | Content |
|---|---|
| `app.py` | Flask server: reads the image, maps each goal to an algorithm |
| `filters.py` | All algorithms, each in its own function |
| `templates/index.html` | The page |
| `static/style.css`, `static/app.js` | Design and page logic |

## Options and algorithms

| User chooses | Function in `filters.py` |
|---|---|
| Convert to grayscale | `to_grayscale` |
| Black & white | `threshold` |
| Brighter / darker | `adjust_brightness` |
| Improve contrast | `contrast_stretching`, `histogram_equalization` |
| Fix dark / bright image | `gamma_correction` |
| Remove noise | `median_filter`, `average_filter` |
| Blur / smooth | `average_filter`, `gaussian_lowpass_filter`, `butterworth_lowpass_filter` |
| Detect edges | `sobel_edges`, `laplacian_edges` |
| Sharpen | `butterworth_sharpening` |
| Frequency filters | `ideal_/gaussian_` + `lowpass_filter`/`highpass_filter` |
| Separate objects | `edge_segmentation` (+ `fill_holes`), `knn_segmentation` |

Note: images larger than 900 px on their longest side are resized before
processing (`MAX_SIDE` in `app.py`).
