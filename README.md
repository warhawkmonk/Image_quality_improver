# Image Quality Improver

PyTorch image restoration, denoising, deblurring, and super-resolution toolkit with a **CPU-only Streamlit web app** and **pretrained 8-epoch checkpoints included** for immediate deployment.

---

## Features

- **5 Trained Models (8 Epochs Each)** ready out of the box:
  - **DeblurUNet** (`4.74M` params) — multi-scale residual U-Net for heavy blur & out-of-focus restoration (`RGB`, `1×`)
  - **RefSRNet** (`566K` params) — differentiable reference-guided super-resolution that selects useful reference images and patches end-to-end (`RGB`, `2×`)
  - **SuperResCNN — Clean** (`299K` params) — 10-layer residual VDSR-style upscaler trained on clean bicubic inputs (`RGB`, `2×`)
  - **SuperResCNN — Noisy** (`299K` params) — noise-robust VDSR-style upscaler (`RGB`, `2×`)
  - **DenoiseCNN** (`186K` params) — 7-layer residual DnCNN impulse/salt-and-pepper denoiser (`Grayscale`, `1×`)
- **CPU-Only Web UI** (`app.py`):
  - Forces `CUDA_VISIBLE_DEVICES=""` and CPU inference (`torch.device("cpu")`) so it deploys reliably on free CPU cloud hosts.
  - **Enhance Image** and side-by-side **Compare Models** modes.
  - **Hann-windowed overlapping tiling** to handle arbitrary high-resolution images seamlessly.
  - **Heavy blur (Deblur match)** simulation preset (`σ = 4.0`), custom degradation sliders, RefSR patch/gate inspector, and a **Saved Benchmarks** tab.
  - Automatically uses procedural synthetic demo images & reference patterns when deployed without the local `5.7 GB` training dataset, so every mode works out of the box with zero third-party image files redistributed.

---

## Project Structure

```text
Image_quality_improver/
├── app.py                        # CPU-only Streamlit web app
├── model_utils.py                # Shared PyTorch architectures, registry, tiling & metrics
├── datasaver.py                  # Dataset downloader/serializer script (base64 JSON shards)
├── requirements.txt              # Deployment dependencies (CPU-only PyTorch wheels)
├── .streamlit/
│   └── config.toml               # Streamlit server & theme configuration
├── model/
│   ├── deblur_v1/
│   │   └── deblur_unet.pth       # DeblurUNet — 8 epochs (18.11 MB)
│   ├── cnn_v1/
│   │   └── denoiser_cnn.pth      # DenoiseCNN — 8 epochs (0.72 MB)
│   ├── sr_v1/
│   │   └── sr_vdsr.pth           # SuperResCNN Clean — 8 epochs (1.15 MB)
│   ├── refsr_v1/
│   │   └── refsr_best.pth        # RefSRNet Noisy — 8 epochs (2.18 MB)
│   ├── compare_8ep/              # 8-epoch head-to-head checkpoints + results.json
│   └── compare_5ep/              # 5-epoch archive checkpoints + results.json
├── image_improve.ipynb           # Baseline denoising / enhancement notebook
├── image_improve_cnn.ipynb       # DenoiseCNN training & evaluation notebook
├── image_upscale_sr.ipynb        # SuperResCNN (VDSR-style) training & evaluation notebook
└── image_refsr.ipynb             # Differentiable multi-reference RefSRNet notebook
```

> **Note:** Third-party dataset photos (`image_folder/`, `sample_assets/`, `model/**/*.png`) and large NumPy caches (`model/**/*.npy`, `~1.8 GB`) are intentionally excluded via `.gitignore`. Only source code, notebooks, benchmark JSON summaries, and trained `.pth` model weights are distributed in this repository.

---

## 8-Epoch Benchmark Summary

Evaluated on the same held-out split (`16,753` train / `400` unseen validation crops, `seed=42`) and unseen test image `image_folder/image_dict_0.json` (`128×128` RGB). Full metrics are stored in [`model/compare_8ep/results.json`](model/compare_8ep/results.json).

| Model | Params | Task | Val 400 PSNR (Gain vs Baseline) | Unseen `image_dict_0.json` PSNR (Gain) | Notes |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **DeblurUNet** (8 ep) | 4.74M | Heavy Blur (`RGB 1×`) | σ=2.5: **23.88 dB** (`+3.26`)<br>σ=4.0: **22.21 dB** (`+3.11`) | σ=2.5: **27.30 dB** (`+2.90`)<br>σ=4.0: **25.67 dB** (`+2.94`) | Train time: `614.0 s` |
| **DenoiseCNN** (8 ep) | 186K | Impulse Noise (`L 1×`) | **35.26 dB** (`+5.97`, MAE `1.69`) | — | Baseline: `29.29 dB` (MAE `2.37`), `337.9 s` |
| **SuperResCNN — Clean** (8 ep) | 299K | Clean SR (`RGB 2×`) | Clean: **27.32 dB** (`+2.24`, MAE `5.87`)<br>Noisy: `24.08 dB` (`+0.45`) | Clean: **31.74 dB** (`+2.84`, MAE `3.59`)<br>Noisy: `25.92 dB` (`-0.14`) | Best for clean images, `302.8 s` |
| **SuperResCNN — Noisy** (8 ep) | 299K | Noisy SR (`RGB 2×`) | Noisy: **25.80 dB** (`+2.18`, MAE `8.01`)<br>Clean: `26.38 dB` (`+1.29`) | Noisy: **29.32 dB** (`+3.25`, MAE `5.28`)<br>Clean: `30.12 dB` (`+1.22`) | Fast noisy upscaler, `306.3 s` |
| **RefSRNet — Noisy** (8 ep) | 566K | Noisy RefSR (`RGB 2×`) | Noisy: **25.99 dB** (`+2.37`, MAE `7.76`)<br>Clean: `26.52 dB` (`+1.44`) | Noisy: **29.56 dB** (`+3.50`, MAE `5.09`)<br>Clean: `30.26 dB` (`+1.36`) | Best noisy 2×, `gate=0.24`, `ent=1.08/1.79`, `patches=6/192`, `844.2 s` |

---

## Quick Start (Local)

```bash
git clone https://github.com/warhawkmonk/Image_quality_improver.git
cd Image_quality_improver

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app runs on CPU at `http://localhost:8501`.

---

## Deploy on Streamlit Community Cloud

Because all pretrained `.pth` weights, `requirements.txt` (CPU PyTorch wheels), and `.streamlit/config.toml` are committed to this repository (with procedural synthetic demo images built into `model_utils.py`), deployment takes less than 2 minutes:

1. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
2. Select repository **`warhawkmonk/Image_quality_improver`**, branch **`main`**.
3. Set **Main file path** to **`app.py`**.
4. Click **Deploy**.

No secrets, API keys, or GPUs are required.

---

## Notebooks Guide

| Notebook | Purpose |
| :--- | :--- |
| [`image_improve.ipynb`](image_improve.ipynb) | Baseline image denoising / restoration experiments |
| [`image_improve_cnn.ipynb`](image_improve_cnn.ipynb) | Grayscale `DenoiseCNN` architecture & training pipeline |
| [`image_upscale_sr.ipynb`](image_upscale_sr.ipynb) | `SuperResCNN` (VDSR-style RGB 2×) training & visualization |
| [`image_refsr.ipynb`](image_refsr.ipynb) | Differentiable multi-reference & patch-selecting `RefSRNet` training pipeline |

To retrain on the full dataset locally, first generate the JSON shards with `python datasaver.py` (which writes into `image_folder/`), then run the corresponding notebook.

---

## Dataset, Privacy & Attribution

- **No third-party photos are redistributed** in this repository. When running without local data, the app uses procedurally generated synthetic demo images and reference textures (or your own uploaded images).
- **Privacy:** User-uploaded images in the Streamlit app are processed in memory and are not written to disk.
- **Training dataset reference:** [`datasaver.py`](datasaver.py) downloads URLs listed in [`madebyollin/megalith-10m`](https://huggingface.co/datasets/madebyollin/megalith-10m). Users running it locally are responsible for complying with the dataset's and original image owners' licensing terms.

---

## License

This repository is released under a **custom MIT-style source-available license with a Non-Claude / Non-Anthropic restriction** — see [`LICENSE`](LICENSE) for the full text.

- **Allowed:** Everyone else may freely use, copy, modify, distribute, and deploy this repository (including code, notebooks, and trained weights), provided the copyright notice and restriction are retained.
- **Excluded:** **Anthropic, PBC**, **Claude**, and any directly related parent, subsidiary, affiliate, contractor, or research entity are **not** permitted to use, copy, train on, evaluate, distill, or redistribute this repository without explicit written permission from the copyright holder.

