"""Experiments.
   python evaluate.py synthetic   -> test on generated scenes with exact ground truth
   python evaluate.py real        -> test on photos in ../Assets/test_images
Results are saved in ../Results"""
import csv, glob, os, sys, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from refocus import refocus, disc

METHODS = ["uniform", "naive", "ours"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Results")
os.makedirs(OUT, exist_ok=True)
APERTURE, DOF = 0.8, 0.08


def save_figure(images, titles, name):
    fig, ax = plt.subplots(1, len(images), figsize=(3.2 * len(images), 3.6))
    for a, im, t in zip(ax, images, titles):
        a.imshow(np.clip(im, 0, 1)); a.set_title(t, fontsize=9); a.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name), dpi=150); plt.close()


def make_scene(size, seed):
    rng = np.random.default_rng(seed)
    bg = cv2.resize(rng.random((6, 6, 3)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(rng.random((size, size, 3)).astype(np.float32), (0, 0), 1.2)
    yy, xx = np.mgrid[0:size, 0:size]
    bg = np.clip(0.55 * bg + 0.6 * (noise - 0.5) + 0.3 + 0.15 * np.sin((xx + yy) / (4 + seed % 5))[..., None], 0, 1).astype(np.float32)

    mask = np.zeros((size, size), np.uint8)
    for _ in range(3):
        c = (int(rng.integers(size * .25, size * .75)), int(rng.integers(size * .25, size * .75)))
        if rng.random() < .5:
            cv2.circle(mask, c, int(rng.integers(size // 12, size // 6)), 1, -1)
        else:
            a = int(rng.integers(size // 14, size // 7))
            cv2.rectangle(mask, (c[0] - a, c[1] - a), (c[0] + a, c[1] + a), 1, -1)
    mask = mask.astype(np.float32)
    fg = np.clip(rng.random(3) * 0.5 + np.array([0.5, 0, 0])[rng.permutation(3)], 0, 1).astype(np.float32)
    fg = np.clip(fg + 0.08 * (noise - 0.5), 0, 1)
    m3 = mask[..., None]
    image = m3 * fg + (1 - m3) * bg

    depth = cv2.GaussianBlur(0.2 + 0.7 * mask, (0, 0), size / 100)
    depth = np.clip(depth + cv2.GaussianBlur(rng.normal(0, 0.03, depth.shape).astype(np.float32), (0, 0), 8), 0, 1)

    radius = APERTURE * 0.03 * size
    gt = m3 * fg + (1 - m3) * cv2.filter2D(bg, -1, disc(radius))

    k = np.ones((3, 3), np.uint8)
    band = (cv2.dilate(mask, k, iterations=int(radius) + 2) - cv2.erode(mask, k, iterations=int(radius) + 2)) > 0
    ys, xs = np.nonzero(mask)
    point = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]))
    return image, depth, gt, band, point


def run_synthetic(n=10, size=512):
    rows = []
    for seed in range(n):
        image, depth, gt, band, point = make_scene(size, seed)
        results = {}
        for m in METHODS:
            t = time.perf_counter()
            out, _ = refocus(image, depth, point, APERTURE, DOF, m)
            ms = 1000 * (time.perf_counter() - t)
            results[m] = out
            rows.append(dict(scene=seed, method=m, psnr=psnr(gt, out, data_range=1),
                             ssim=ssim(gt, out, channel_axis=2, data_range=1),
                             psnr_boundary=psnr(gt[band], out[band], data_range=1), time_ms=ms))
        if seed == 0:
            ys, xs = np.nonzero(band)
            y0, x0 = max(ys.min() - 5, 0), max(xs.min() - 5, 0)
            crop = lambda im: im[y0:y0 + 190, x0:x0 + 190]
            save_figure([crop(image), crop(gt)] + [crop(results[m]) for m in METHODS],
                        ["Input", "Ground truth", "Uniform blur", "Naive depth blur", "Ours"], "synthetic_example.png")
    with open(os.path.join(OUT, "synthetic_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\nSynthetic test: {n} scenes of {size}x{size}")
    print(f"{'method':<10}{'PSNR':>8}{'SSIM':>8}{'PSNR(boundary)':>16}{'time ms':>9}")
    for m in METHODS:
        r = [x for x in rows if x["method"] == m]
        print(f"{m:<10}{np.mean([x['psnr'] for x in r]):>8.2f}{np.mean([x['ssim'] for x in r]):>8.3f}"
              f"{np.mean([x['psnr_boundary'] for x in r]):>16.2f}{np.mean([x['time_ms'] for x in r]):>9.0f}")


def sharpness(img, mask):
    lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    return float(lap[mask].var())


def run_real(folder):
    from refocus import get_depth
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.jpeg")) + glob.glob(os.path.join(folder, "*.png")))
    if not files:
        sys.exit("no images found in " + folder)
    rows = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        s = 900 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t = time.perf_counter(); depth = get_depth(img); depth_ms = 1000 * (time.perf_counter() - t)
        h, w = depth.shape
        near = np.unravel_index(np.argmax(cv2.GaussianBlur(depth, (0, 0), 15)), depth.shape)   # (row, col) of nearest region
        for pname, point in [("near", (int(near[1]), int(near[0]))), ("center", (w // 2, h // 2))]:
            outs = {}
            for m in METHODS:
                t = time.perf_counter(); out, size = refocus(img, depth, point, APERTURE, DOF, m); ms = 1000 * (time.perf_counter() - t)
                outs[m] = out
                in_focus, blurred = size < 0.5, size > 0.5 * size.max()
                rows.append(dict(image=name, focus=pname, method=m, time_ms=ms, depth_ms=depth_ms,
                                 sharp_in_focus=sharpness(out, in_focus) / sharpness(img, in_focus),
                                 sharp_in_blur=sharpness(out, blurred) / sharpness(img, blurred)))
            save_figure([img] + [outs[m] for m in METHODS], ["Input", "Uniform blur", "Naive depth blur", "Ours"], f"{name}_{pname}.png")
        print("done", name)
    with open(os.path.join(OUT, "real_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"\nReal photos: {len(files)} images x 2 focus points")
    print("sharp_in_focus: ideal = 1 (focus kept) | sharp_in_blur: ideal = 0 (background blurred)")
    print(f"{'method':<10}{'in focus':>10}{'in blur':>9}{'time ms':>9}")
    for m in METHODS:
        r = [x for x in rows if x["method"] == m]
        print(f"{m:<10}{np.nanmean([x['sharp_in_focus'] for x in r]):>10.2f}{np.nanmean([x['sharp_in_blur'] for x in r]):>9.3f}{np.mean([x['time_ms'] for x in r]):>9.0f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "real":
        run_real(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Assets", "test_images"))
    else:
        run_synthetic()