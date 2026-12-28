"""Interactive refocusing demo (OpenCV only).   Run:  python main.py
Use the 'Open image' button to choose a photo, then click on the photo to choose the focus point."""
import cv2
import numpy as np
from refocus import get_depth, refocus

BG, PANEL, TEXT, MUTED, ACCENT = (34, 30, 30), (52, 47, 47), (240, 240, 240), (150, 150, 150), (22, 115, 249)
PW = PH = 400 
PAD = 20
PY = 90 
CY = PY + PH + 25                      
W = 3 * PW + 4 * PAD
H = CY + 110
MAX_SIDE = 640                        

SLIDERS = [("Aperture (blur strength)", 20, 340, 0.0, 1.0),          
           ("Depth of field (in-focus range)", 400, 340, 0.0, 0.4)]
BUTTONS = [("Uniform", 790, "uniform"), ("Naive", 900, "naive"), ("Ours", 1010, "ours")]
OPEN_BTN = (W - 170, 15, 150)         
SAVE_BTN = (1130, 130)                 

S = {}                                


def text(c, s, org, scale=0.55, color=TEXT, thick=1):
    cv2.putText(c, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def rounded(c, x, y, w, h, color):
    r = h // 2
    cv2.rectangle(c, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.circle(c, (x + r, y + r), r, color, -1)
    cv2.circle(c, (x + w - r, y + r), r, color, -1)


def fit(img):
    """Resize an image to fit inside a panel. Returns image, scale, x offset, y offset."""
    h, w = img.shape[:2]
    s = min(PW / w, PH / h)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return small, s, (PW - small.shape[1]) // 2, (PH - small.shape[0]) // 2


def panel_x(i):
    return PAD + i * (PW + PAD)


def to_bgr(img):
    return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def draw():
    c = np.full((H, W, 3), BG, np.uint8)
    text(c, "AI-Assisted Depth-Aware Refocusing", (PAD, 45), 0.9, TEXT, 2)
    x, y, w = OPEN_BTN
    rounded(c, x, y, w, 36, ACCENT)
    text(c, "Open image", (x + 25, y + 24), 0.6, TEXT)

    images = [to_bgr(S["img"]), to_bgr(S["result"]), S["depth_viz"]]
    titles = ["Input (click to focus)", "Refocused (%s)" % S["method"], "Estimated depth (bright = near)"]
    for i in range(3):
        px = panel_x(i)
        text(c, titles[i], (px, PY - 10), 0.55, MUTED)
        cv2.rectangle(c, (px, PY), (px + PW, PY + PH), PANEL, -1)
        small, s, ox, oy = fit(images[i])
        c[PY + oy:PY + oy + small.shape[0], px + ox:px + ox + small.shape[1]] = small
        if i < 2 and S["loaded"]:      # green cross at the focus point
            mx, my = int(S["point"][0] * s) + px + ox, int(S["point"][1] * s) + PY + oy
            cv2.drawMarker(c, (mx, my), (0, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    if not S["loaded"]:
        text(c, "Press 'Open image' to start", (panel_x(0) + 80, PY + PH // 2), 0.6, MUTED)

    for k, (name, sx, sw, lo, hi) in enumerate(SLIDERS):           # sliders
        v = S["values"][k]
        text(c, name, (sx, CY + 15), 0.5, MUTED)
        text(c, "%.2f" % v, (sx + sw - 40, CY + 15), 0.5, TEXT)
        fx = int((v - lo) / (hi - lo) * sw)
        rounded(c, sx, CY + 47, sw, 6, PANEL)
        rounded(c, sx, CY + 47, max(fx, 6), 6, ACCENT)
        cv2.circle(c, (sx + fx, CY + 50), 9, TEXT, -1, cv2.LINE_AA)
        cv2.circle(c, (sx + fx, CY + 50), 9, ACCENT, 2, cv2.LINE_AA)

    text(c, "Method", (BUTTONS[0][1], CY + 15), 0.5, MUTED)         # method buttons
    for name, bx, m in BUTTONS:
        on = S["method"] == m
        rounded(c, bx, CY + 32, 100, 36, ACCENT if on else PANEL)
        text(c, name, (bx + 50 - 5 * len(name), CY + 56), 0.55, TEXT if on else MUTED)
    rounded(c, SAVE_BTN[0], CY + 32, SAVE_BTN[1], 36, PANEL)
    text(c, "Save PNG", (SAVE_BTN[0] + 22, CY + 56), 0.55, TEXT)

    if S["status"]:
        text(c, S["status"], (W // 2 - 100, CY + 95), 0.6, ACCENT, 2)
    return c


def show_status(msg):
    """Show a message right now (used before slow steps)."""
    S["status"] = msg
    cv2.imshow("Refocus", draw())
    cv2.waitKey(1)


def set_image(img, depth):
    S["img"], S["depth"], S["result"] = img, depth, img
    S["point"] = (img.shape[1] // 2, img.shape[0] // 2)
    S["depth_viz"] = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    S["loaded"] = True


def pick_file():
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    root.destroy()
    return path


def open_image():
    path = pick_file()
    bgr = cv2.imread(path) if path else None
    if bgr is None:
        S["status"] = ""
        return
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    show_status("Estimating depth... (first time downloads the model)")
    set_image(img, get_depth(img))
    S["status"] = ""


def render():
    """Recompute the refocused image with the current settings."""
    show_status("Rendering...")
    S["result"], _ = refocus(S["img"], S["depth"], S["point"], S["values"][0], S["values"][1], S["method"])
    S["status"] = ""


def set_slider(k, mouse_x):
    _, sx, sw, lo, hi = SLIDERS[k]
    S["values"][k] = lo + (hi - lo) * min(max((mouse_x - sx) / sw, 0), 1)


def inside(x, y, bx, by, bw, bh):
    return bx <= x <= bx + bw and by <= y <= by + bh


def mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if inside(x, y, OPEN_BTN[0], OPEN_BTN[1], OPEN_BTN[2], 36):
            open_image()
            if S["loaded"]:
                render()
            return
        if not S["loaded"]:
            return
        for i in (0, 1):
            if inside(x, y, panel_x(i), PY, PW, PH):
                _, s, ox, oy = fit(S["img"])
                ix, iy = int((x - panel_x(i) - ox) / s), int((y - PY - oy) / s)
                h, w = S["img"].shape[:2]
                if 0 <= ix < w and 0 <= iy < h:
                    S["point"] = (ix, iy)
                    render()
                return
        for k, (_, sx, sw, _, _) in enumerate(SLIDERS): 
            if inside(x, y, sx - 10, CY + 30, sw + 20, 40):
                S["drag"] = k
                set_slider(k, x)
                return
        for _, bx, m in BUTTONS:              
            if inside(x, y, bx, CY + 32, 100, 36):
                S["method"] = m
                render()
                return
        if inside(x, y, SAVE_BTN[0], CY + 32, SAVE_BTN[1], 36):   
            cv2.imwrite("saved.png", to_bgr(S["result"]))
            S["status"] = "Saved as saved.png"
    elif event == cv2.EVENT_MOUSEMOVE and S["drag"] is not None:
        set_slider(S["drag"], x)
    elif event == cv2.EVENT_LBUTTONUP and S["drag"] is not None:
        S["drag"] = None
        render()


def main():
    blank = np.full((400, 400, 3), 0.2, np.float32)
    S.update(values=[0.8, 0.08], method="ours", status="", drag=None, loaded=False)
    set_image(blank, np.zeros((400, 400), np.float32))
    S["loaded"] = False
    cv2.namedWindow("Refocus", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Refocus", mouse)
    while True:
        cv2.imshow("Refocus", draw())
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty("Refocus", cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()