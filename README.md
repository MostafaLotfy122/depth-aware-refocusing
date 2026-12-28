# AI-Assisted Depth-Aware Refocusing (Topic 07)

Change the focus of a photo after it was taken. Pipeline: Depth Anything V2 (pretrained) -> guided-filter depth refinement -> per-pixel blur size -> boundary-aware layered disc blur. Three methods are compared: `uniform`, `naive` (raw depth, Gaussian), `ours`.

## Structure
- `Source_Code/` : `main.py` (demo), `refocus.py` (method), `evaluate.py` (experiments), `requirements.txt`
- `Assets/test_images/` : 6 photos for the real-photo test (`image.png` to `image6.jpg`), collected from the internet and used only for non-commercial academic evaluation. Copyright belongs to the original owners.
- `Results/` : figures and CSV files written by `evaluate.py`
- `Paper.pdf`, `Demo.mp4`

## Installation
Python 3.10+ (tested with Python 3.13.7). Internet is needed on first run to download Depth Anything V2 Small (~100 MB).

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r Source_Code/requirements.txt

Versions used: numpy 2.5.5, opencv-python 5.1.0.95, scikit-image 0.26.0, torch 2.15.0, transformers 5.24.1.
On Linux, `tkinter` may need `sudo apt install python3-tk`.

## Run the demo
    cd Source_Code
    python main.py
Click **Open image**, click the photo to set the focus point, use the Aperture and Depth-of-field sliders, switch Uniform / Naive / Ours, **Save PNG** writes `saved.png`. Press `q` or `Esc` to quit.

## Reproduce the experiments
    cd Source_Code
    python evaluate.py synthetic    # 10 generated scenes with ground truth (fixed seeds)
    python evaluate.py real         # photos in Assets/test_images
Outputs go to `Results/` (CSV files and comparison figures). The real test runs on every `.jpg`, `.jpeg` and `.png` in `Assets/test_images/`; you can also put your own photos there.

## External components, licenses and AI usage
- Depth Anything V2 Small (Apache-2.0), used pretrained without training.
- OpenCV, NumPy, PyTorch, Transformers, scikit-image, Matplotlib, Pillow (open-source licenses).
- My contribution: depth refinement, blur-size computation, boundary-aware layered blur (`refocus.py`), the demo and the experiments.
- AI usage: Claude (Anthropic) was used to help design the project architecture, to help write and review the code, and to help draft the README and the report text. I tested the code, ran all the experiments, and I can explain every part of the work.

## Known limitations
Monocular depth is relative and fails on glass, mirrors, hair and thin objects. Strong background texture can leak into the refined depth. Real-photo metrics are sharpness proxies, not perceptual scores. Some test images are collages of several photos, so depth is estimated over the whole grid at once.

## References
1. L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng and H. Zhao, "Depth Anything V2," in Advances in Neural Information Processing Systems (NeurIPS), 2024. arXiv:2406.09414.
2. K. He, J. Sun and X. Tang, "Guided image filtering," IEEE Trans. Pattern Anal. Mach. Intell., vol. 35, no. 6, pp. 1397-1409, 2013.
3. M. Potmesil and I. Chakravarty, "A lens and aperture camera model for synthetic image generation," ACM SIGGRAPH Computer Graphics, vol. 15, no. 3, pp. 297-305, 1981.
4. Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," IEEE Trans. Image Process., vol. 13, no. 4, pp. 600-612, 2004.