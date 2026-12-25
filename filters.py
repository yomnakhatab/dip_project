"""
All image processing algorithms, written by hand with NumPy and loops.
No ready-made filters (no cv2, no scipy).

An image is a uint8 NumPy array:
    grayscale -> shape (height, width)
    RGB       -> shape (height, width, 3)
"""
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clip_uint8(img):
    """Round, keep values inside 0..255 and convert to uint8."""
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def per_channel(img, func, *args):
    """Run a grayscale function on a gray image, or on R, G and B separately."""
    if img.ndim == 2:
        return func(img, *args)
    return np.dstack([func(img[:, :, c], *args) for c in range(3)])


def neighbourhood(channel, size):
    """
    Yield (i, j, shifted_image) for every position of a size x size window.
    shifted_image[y, x] is the neighbour (i, j) of pixel (y, x).
    Border pixels are repeated (replicate padding).
    """
    h, w = channel.shape
    padded = np.pad(channel, size // 2, mode="edge")
    for i in range(size):
        for j in range(size):
            yield i, j, padded[i:i + h, j:j + w]


def convolve(gray, kernel):
    """Slide the kernel over the image: sum of (weight * neighbour)."""
    out = np.zeros(gray.shape, dtype=np.float64)
    for i, j, shifted in neighbourhood(gray.astype(np.float64), kernel.shape[0]):
        out += kernel[i, j] * shifted
    return out


# ---------------------------------------------------------------------------
# Point operations
# ---------------------------------------------------------------------------
def to_grayscale(img):
    """Gray = 0.299 R + 0.587 G + 0.114 B"""
    if img.ndim == 2:
        return img
    r, g, b = [img[:, :, c].astype(np.float64) for c in range(3)]
    return clip_uint8(0.299 * r + 0.587 * g + 0.114 * b)


def threshold(img, t=128):
    """Black & white: pixel >= t becomes 255, otherwise 0."""
    gray = to_grayscale(img)
    return np.where(gray >= t, 255, 0).astype(np.uint8)


def adjust_brightness(img, bias=40):
    """Add a bias to every pixel, then clip to 0..255."""
    return clip_uint8(img.astype(np.float64) + bias)


def gamma_correction(img, gamma=1.0):
    """out = 255 * (in / 255) ^ gamma.  gamma < 1 brightens, gamma > 1 darkens."""
    return clip_uint8(255.0 * (img / 255.0) ** gamma)


def _apply_on_luminance(img, func):
    """
    Contrast operations work on intensity. For RGB we change the intensity and
    add the same difference to R, G and B, so the colors do not shift much.
    """
    if img.ndim == 2:
        return func(img)
    gray = to_grayscale(img)
    difference = func(gray).astype(np.float64) - gray
    return clip_uint8(img + difference[:, :, None])


def _stretch_gray(gray):
    low, high = int(gray.min()), int(gray.max())
    if low == high:                      # flat image, nothing to stretch
        return gray
    return clip_uint8((gray.astype(np.float64) - low) * 255.0 / (high - low))


def contrast_stretching(img):
    """out = (in - min) * 255 / (max - min)"""
    return _apply_on_luminance(img, _stretch_gray)


def _equalize_gray(gray):
    histogram = np.zeros(256, dtype=np.int64)
    for value in gray.ravel():           # count every gray level
        histogram[value] += 1

    cdf = np.zeros(256, dtype=np.int64)  # cumulative histogram
    total = 0
    for level in range(256):
        total += histogram[level]
        cdf[level] = total

    cdf_min = cdf[cdf > 0][0]
    if cdf_min == gray.size:             # only one gray level
        return gray
    mapping = clip_uint8((cdf - cdf_min) * 255.0 / (gray.size - cdf_min))
    return mapping[gray]


def histogram_equalization(img):
    """Spread the gray levels using the cumulative histogram."""
    return _apply_on_luminance(img, _equalize_gray)


# ---------------------------------------------------------------------------
# Spatial filters
# ---------------------------------------------------------------------------
def _average_gray(gray, size):
    kernel = np.ones((size, size)) / (size * size)
    return clip_uint8(convolve(gray, kernel))


def average_filter(img, size=3):
    """Each pixel becomes the mean of its size x size neighbourhood."""
    return per_channel(img, _average_gray, size)


def _median_gray(gray, size):
    window = np.stack([shifted for _, _, shifted in neighbourhood(gray, size)])
    return clip_uint8(np.median(window, axis=0))


def median_filter(img, size=3):
    """Each pixel becomes the median of its size x size neighbourhood."""
    return per_channel(img, _median_gray, size)


def sobel_magnitude(img):
    """Gradient strength sqrt(Gx^2 + Gy^2) as float values."""
    gray = to_grayscale(img)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    ky = kx.T
    gx = convolve(gray, kx)
    gy = convolve(gray, ky)
    return np.sqrt(gx ** 2 + gy ** 2)


def sobel_edges(img):
    return clip_uint8(sobel_magnitude(img))


def laplacian_edges(img):
    """Second derivative; we show its absolute value."""
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return clip_uint8(np.abs(convolve(to_grayscale(img), kernel)))


# ---------------------------------------------------------------------------
# Frequency domain filters (FFT)
# ---------------------------------------------------------------------------
def distance_matrix(shape):
    """D(u, v): distance of every frequency from the center of the spectrum."""
    h, w = shape
    u = np.arange(h) - h // 2
    v = np.arange(w) - w // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def ideal_lowpass(shape, d0):
    return (distance_matrix(shape) <= d0).astype(np.float64)


def gaussian_lowpass(shape, d0):
    return np.exp(-(distance_matrix(shape) ** 2) / (2.0 * d0 ** 2))


def butterworth_lowpass(shape, d0, n=2):
    return 1.0 / (1.0 + (distance_matrix(shape) / d0) ** (2 * n))


def apply_frequency_filter(gray, H):
    """FFT -> move zero frequency to center -> multiply by H -> inverse FFT."""
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * H)))


def _lowpass_gray(gray, make_filter, d0):
    return clip_uint8(apply_frequency_filter(gray, make_filter(gray.shape, d0)))


def _highpass_gray(gray, make_filter, d0):
    H = 1.0 - make_filter(gray.shape, d0)       # high pass = 1 - low pass
    return clip_uint8(np.abs(apply_frequency_filter(gray, H)))


def ideal_lowpass_filter(img, d0=40):
    return per_channel(img, _lowpass_gray, ideal_lowpass, d0)


def gaussian_lowpass_filter(img, d0=40):
    return per_channel(img, _lowpass_gray, gaussian_lowpass, d0)


def butterworth_lowpass_filter(img, d0=40):
    return per_channel(img, _lowpass_gray, butterworth_lowpass, d0)


def ideal_highpass_filter(img, d0=30):
    return _highpass_gray(to_grayscale(img), ideal_lowpass, d0)


def gaussian_highpass_filter(img, d0=30):
    return _highpass_gray(to_grayscale(img), gaussian_lowpass, d0)


def _sharpen_gray(gray, d0, amount):
    H = 1.0 - butterworth_lowpass(gray.shape, d0)
    details = apply_frequency_filter(gray, H)
    return clip_uint8(gray + amount * details)  # original + edges


def butterworth_sharpening(img, d0=30, amount=1.0):
    return per_channel(img, _sharpen_gray, d0, amount)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def dilate(binary):
    """3x3 dilation of a True/False image (True if any neighbour is True)."""
    out = np.zeros(binary.shape, dtype=bool)
    for _, _, shifted in neighbourhood(binary, 3):
        out |= shifted
    return out


def erode(binary):
    """3x3 erosion (True only if all neighbours are True)."""
    return ~dilate(~binary)


def fill_holes(edges):
    """
    Morphological hole filling.
    Start from the non-edge pixels on the image border (the background) and keep
    dilating them without crossing edges: X = dilate(X) AND NOT edges.
    Everything the background cannot reach is an object.
    """
    free = ~edges
    background = np.zeros(edges.shape, dtype=bool)
    background[0, :] = free[0, :]
    background[-1, :] = free[-1, :]
    background[:, 0] = free[:, 0]
    background[:, -1] = free[:, -1]

    while True:
        grown = background.copy()           # 4-connected dilation
        grown[1:, :] |= background[:-1, :]
        grown[:-1, :] |= background[1:, :]
        grown[:, 1:] |= background[:, :-1]
        grown[:, :-1] |= background[:, 1:]
        grown &= free
        if np.array_equal(grown, background):
            return ~background
        background = grown


def edge_segmentation(img, t=80):
    """Sobel edges -> threshold -> close small gaps -> fill holes -> cut out."""
    smooth = average_filter(to_grayscale(img), 3)
    edges = sobel_magnitude(smooth) > t
    closed = dilate(edges)
    mask = erode(fill_holes(closed))
    if img.ndim == 2:
        return np.where(mask, img, 0).astype(np.uint8)
    return np.where(mask[:, :, None], img, 0).astype(np.uint8)


def knn_segmentation(img, samples, k=3):
    """
    KNN color segmentation.
    samples: list of (x, y, class_id), with x and y between 0 and 1,
             taken from the points the user clicked on the image.
    Every pixel gets the class that most of its k nearest samples belong to,
    then it is painted with the average color of that class.
    """
    color = img if img.ndim == 3 else np.dstack([img] * 3)
    h, w = color.shape[:2]

    train_colors, train_labels = [], []
    for x, y, label in samples:
        cx, cy = min(int(x * w), w - 1), min(int(y * h), h - 1)
        patch = color[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].reshape(-1, 3)
        train_colors.extend(patch)
        train_labels.extend([label] * len(patch))

    train_colors = np.array(train_colors, dtype=np.float32)
    train_labels = np.array(train_labels)
    classes = np.unique(train_labels)
    if len(classes) < 2:
        raise ValueError("KNN needs points from at least 2 different classes.")
    k = min(k, len(train_colors))

    pixels = color.reshape(-1, 3).astype(np.float32)
    result = np.zeros(len(pixels), dtype=np.int64)
    for start in range(0, len(pixels), 20000):       # in blocks to save memory
        block = pixels[start:start + 20000]
        distances = ((block[:, None, :] - train_colors[None, :, :]) ** 2).sum(axis=2)
        nearest = np.argsort(distances, axis=1, kind="stable")[:, :k]
        nearest_labels = train_labels[nearest]
        votes = np.stack([(nearest_labels == c).sum(axis=1) for c in classes], axis=1)
        result[start:start + 20000] = classes[votes.argmax(axis=1)]

    out = np.zeros_like(pixels)
    for c in classes:
        out[result == c] = train_colors[train_labels == c].mean(axis=0)
    return clip_uint8(out.reshape(h, w, 3))


# ---------------------------------------------------------------------------
# Noise (bonus, to test the noise removal filters)
# ---------------------------------------------------------------------------
def add_salt_pepper_noise(img, amount=0.05):
    out = img.copy()
    random = np.random.random(img.shape[:2])
    out[random < amount / 2] = 0                             # pepper
    out[(random >= amount / 2) & (random < amount)] = 255    # salt
    return out


def add_gaussian_noise(img, sigma=20):
    noise = np.random.normal(0, sigma, img.shape)
    return clip_uint8(img + noise)
