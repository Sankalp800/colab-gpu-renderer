# Colab GPU Video Renderer

A Python + FFmpeg video-rendering project designed to be developed locally on **Windows (Google Antigravity)** and executed remotely on **Google Colab's GPU runtime (NVIDIA NVENC)** with automatic CPU fallback and Google Drive output storage.

> **Important Note:** Google Colab's GPU is isolated inside Colab's cloud VM and is **not** directly accessible from your local Windows terminal. This project uses the standard, supported workflow: edit locally -> push to GitHub -> run the Colab notebook -> save final videos to Google Drive.

## Project Structure

```text
colab-gpu-renderer/
├── config/
│   └── render_config.yaml      # Default resolution, FPS, bitrate, format, encoding settings
├── notebooks/
│   └── colab_gpu_render.ipynb  # Ready-to-run Google Colab notebook
├── src/
│   ├── __init__.py
│   ├── cli.py                  # CLI flags & entry point logic
│   ├── config.py               # YAML config loader + validation + overrides
│   ├── ffmpeg_runner.py        # FFmpeg execution with tqdm progress bar & ffprobe helpers
│   ├── gpu_detect.py           # nvidia-smi + NVENC runtime probe + CPU fallback
│   ├── logger.py               # Console + file logging
│   └── renderer.py             # Single file, concat directory, and demo renderer
├── input/                      # Local input videos (git-ignored)
├── output/                     # Local rendered outputs (git-ignored)
├── logs/                       # Timestamped render logs (git-ignored)
├── render.py                   # Top-level script entry point
├── requirements.txt            # Python dependencies
└── .gitignore
```

## Quick Start Workflow (Windows → GitHub → Colab)

### 1. Develop & Test Locally (Windows PowerShell)

```powershell
cd colab-gpu-renderer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Check GPU / FFmpeg / NVENC status
python render.py --check-gpu

# Run a quick 3-second demo render
python render.py --demo --demo-duration 3 --width 1280 --height 720 --fps 30 --bitrate 5M --format mp4
```

### 2. Push Your Project to GitHub

```powershell
git init
git add .
git commit -m "Initial colab-gpu-renderer setup"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### 3. Run on Google Colab GPU

1. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/colab_gpu_render.ipynb` (or open it directly from your GitHub repo).
2. Select **Runtime → Change runtime type → Hardware accelerator → GPU (e.g., T4)**.
3. In Step 2, paste your `GITHUB_REPO_URL` (or copy the project folder to `/MyDrive/colab_gpu_renderer/project`).
4. In Step 5, adjust `WIDTH`, `HEIGHT`, `FPS`, `BITRATE`, `OUTPUT_FORMAT`, `ENCODING_MODE`, or toggle `RUN_DEMO`.
   - For your own footage, upload clips to Google Drive: `MyDrive/colab_gpu_renderer/input/` and set `RUN_DEMO = False`.
5. Run all cells (**Runtime → Run all**).
6. Final rendered files are saved directly to `MyDrive/colab_gpu_renderer/output/`, and logs to `MyDrive/colab_gpu_renderer/logs/`.

## Changing Video Settings

Edit `config/render_config.yaml` for defaults, or override on the command line:

| Setting | YAML Key | CLI Flag | Example |
| :--- | :--- | :--- | :--- |
| Resolution | `video.width`, `video.height` | `--width`, `--height` | `--width 1080 --height 1920` |
| Frame Rate | `video.fps` | `--fps` | `--fps 60` |
| Bitrate | `video.bitrate` | `--bitrate` | `--bitrate 12M` |
| Container | `video.output_format` | `--format` | `--format mp4` (`mp4`, `mov`, `mkv`) |
| Scaling | `video.scale_mode` | `--scale-mode` | `--scale-mode crop` (`pad`, `crop`, `stretch`) |
| GPU/CPU Mode | `encoding.mode` | `--mode` | `--mode auto` (`auto`, `gpu`, `cpu`) |
| Codec Family | `encoding.codec_family` | `--codec` | `--codec h264` (`h264`, `hevc`) |

## Common Commands

```powershell
# Render a single clip as vertical 1080x1920 @ 60fps
python render.py --input input\clip.mp4 --output output\reel --width 1080 --height 1920 --fps 60 --bitrate 12M --scale-mode crop

# Concatenate all clips in input\ into one MP4
python render.py --input-dir input --output output\montage.mp4 --width 1920 --height 1080 --fps 30

# Force CPU encoding
python render.py --demo --mode cpu

# Force GPU encoding (fails if NVENC is unavailable)
python render.py --demo --mode gpu
```

## Troubleshooting

- **`FFmpeg executable not found`**: Install FFmpeg locally (`winget install Gyan.FFmpeg`) or let Step 3 of the Colab notebook install it.
- **NVENC probe failed**: In `auto` mode, the renderer logs a warning and automatically falls back to CPU (`libx264`/`libx265`). Check that Colab runtime is set to **GPU**.
- **Logs**: Inspect `logs/render_*.log` locally or `MyDrive/colab_gpu_renderer/logs/` on Drive.
