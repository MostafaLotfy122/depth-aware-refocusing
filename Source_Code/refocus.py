"""Depth-aware refocusing: depth -> refine -> blur size per pixel -> blur."""
import cv2
import numpy as np



_model = None

def get_depth(img):
    global _model
    from PIL import Image
    from transformers import pipeline
    if _model is None:
        _model = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    out = _model(Image.fromarray((img * 255).astype(np.uint8)))
    d = np.array(out["depth"], dtype=np.float32)
    return (d - d.min()) / (d.max() - d.min() + 1e-8)


def guided_filter(guide, src, r=8, eps=1e-3):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mg, ms = box(guide), box(src)
    a = (box(guide * src) - mg * ms) / (box(guide * guide) - mg * mg + eps)
    b = ms - a * mg
    return box(a) * guide + box(b)

def refine_depth(depth, img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    d = guided_filter(gray, depth)
    d = guided_filter(gray, d)
    return np.clip(d, 0, 1)


def blur_size(depth, point, aperture, dof, max_blur):
    x, y = point
    focus = np.median(depth[max(0, y - 4):y + 5, max(0, x - 4):x + 5])  
    dist = np.maximum(np.abs(depth - focus) - dof, 0)                 
    return aperture * max_blur * np.clip(dist / 0.5, 0, 1)                


def disc(r):
    n = 2 * int(np.ceil(r)) + 1
    k = np.zeros((n, n), np.float32)
    cv2.circle(k, (n // 2, n // 2), max(int(round(r)), 1), 1, -1)
    return k / k.sum()

def gauss(r):
    n = 2 * int(np.ceil(2 * r)) + 1
    g = cv2.getGaussianKernel(n, max(r / 2, 0.3))
    return (g @ g.T).astype(np.float32)

def layered_blur(img, size, kernel, boundary_aware, levels=8):
    """Blur the image at several radii and mix them per pixel according to `size`.
    boundary_aware: sharper pixels are NOT used as sources for more blurred pixels
    (normalized convolution), so the sharp object does not leak into the background."""
    if size.max() < 0.5:
        return img.copy()
    radii = np.linspace(0, size.max(), levels)
    step = radii[1]
    out = np.zeros_like(img)
    for k, r in enumerate(radii):
        weight = np.clip(1 - np.abs(size - r) / step, 0, 1) 
        if k == 0:
            layer = img
        elif boundary_aware:
            w = np.ones_like(size) if k == 1 else np.clip(size / radii[k - 1], 0, 1)
            num = cv2.filter2D(img * w[..., None], -1, kernel(r))
            den = cv2.filter2D(w, -1, kernel(r))[..., None]
            layer = np.where(den > 1e-3, num / np.maximum(den, 1e-3), img)
        else:
            layer = cv2.filter2D(img, -1, kernel(r))
        out += layer * weight[..., None]
    return np.clip(out, 0, 1)


def refocus(img, depth, point, aperture=0.8, dof=0.08, method="ours"):
    """method: 'uniform' (blur everything equally), 'naive' (depth blur), 'ours' (full method)."""
    max_blur = 0.03 * max(img.shape[:2])
    if method == "ours":
        depth = refine_depth(depth, img)
    size = blur_size(depth, point, aperture, dof, max_blur)
    if method == "uniform":
        return cv2.filter2D(img, -1, gauss(max(float(size.mean()), 0.5))), size
    if method == "naive":
        return layered_blur(img, size, gauss, boundary_aware=False), size
    return layered_blur(img, size, disc, boundary_aware=True), size