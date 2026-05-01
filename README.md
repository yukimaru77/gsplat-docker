# gsplat-docker: Gaussian Splatting in Docker (ARM64 / Blackwell)

Docker-only setup for running [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.5.3) on ARM64 NVIDIA GPUs (Grace Blackwell).

## Quick Start

```bash
# Build
docker build -t gsplat-arm64:latest .

# Run (results are saved to ./results/)
docker run --gpus all --ipc=host \
  -v $(pwd)/results:/app/results \
  gsplat-arm64:latest

# Or with Docker Compose
docker compose up
```

---

## Input / Output Overview

### Test: `image_fitting.py`

Fits 100,000 random 3D Gaussians to a target 2D image over 1000 iterations using differentiable rasterization.

### Input

| Item | Description |
|------|-------------|
| **Target image** | Synthetic 256x256 RGB image (generated in code, no external file needed) |
| **Image pattern** | Top-left quadrant: red `(1,0,0)`, bottom-right quadrant: blue `(0,0,1)`, elsewhere: white `(1,1,1)` |
| **Format** | In-memory `torch.Tensor`, shape `(256, 256, 3)`, dtype `float32`, range `[0, 1]` |
| **Custom image** | Optionally pass `--img_path <path>` to use any `.png` / `.jpg` / `.bmp` file |

### Output

| File | Format | Description |
|------|--------|-------------|
| `results/training.gif` | GIF89a, 256x256, 200 frames | Animated training progression (every 5th iteration) |
| `results/first_frame.png` | PNG, 256x256, RGB | Iteration 0 — random Gaussians (blurry blob) |
| `results/final_frame.png` | PNG, 256x256, RGB | Iteration 995 — converged result matching target |

### Visual Result

**Iteration 0 (random init) → Iteration 995 (converged)**

| First Frame | Final Frame | Target |
|:-----------:|:-----------:|:------:|
| ![first](results/first_frame.png) | ![final](results/final_frame.png) | Red top-left, Blue bottom-right, White elsewhere |

- **Loss**: 0.564 → 0.001 (MSE)
- **Iterations**: 1000
- **Gaussians**: 100,000

---

## Prerequisites

- Docker 29.3+ with Docker Compose v2
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- NVIDIA GPU with CUDA driver >= 12.8
- Tested on: NVIDIA GB10 (Grace Blackwell, compute capability 12.0, ARM64)

## Docker Image Details

| Property | Value |
|----------|-------|
| Base image | `nvcr.io/nvidia/pytorch:25.04-py3` |
| PyTorch | 2.7.0 |
| CUDA Toolkit | 12.8 |
| Architecture | aarch64 (ARM64) |
| CUDA arch target | sm_120 (Blackwell) |
| Image size | ~35 GB |
| gsplat version | 1.5.3 |

## Custom Usage

### Fit a custom image

```bash
docker run --gpus all --ipc=host \
  -v $(pwd)/results:/app/results \
  -v /path/to/your/image.png:/app/input.png \
  gsplat-arm64:latest \
  python examples/image_fitting.py --save_imgs --img_path /app/input.png
```

### Adjust parameters

```bash
docker run --gpus all --ipc=host \
  -v $(pwd)/results:/app/results \
  gsplat-arm64:latest \
  python examples/image_fitting.py \
    --save_imgs \
    --num_points 50000 \
    --iterations 2000 \
    --lr 0.005 \
    --model_type 2dgs
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--height` | 256 | Image height (pixels) |
| `--width` | 256 | Image width (pixels) |
| `--num_points` | 100000 | Number of Gaussians |
| `--iterations` | 1000 | Training iterations |
| `--lr` | 0.01 | Learning rate |
| `--save_imgs` | False | Save training GIF |
| `--img_path` | None | Path to custom target image (`.png`, `.jpg`, `.bmp`) |
| `--model_type` | `3dgs` | Model type: `3dgs` or `2dgs` |

## File Structure

```
gsplat-docker-project/
├── Dockerfile              # Multi-stage Docker build (NGC PyTorch base)
├── docker-compose.yml      # Compose config with GPU access
├── .dockerignore            # Build context exclusions
├── requirements.txt         # Pinned Python dependencies
├── setup.py                 # gsplat build script
├── pyproject.toml           # Build system config
├── gsplat/                  # gsplat library source + CUDA kernels
├── examples/
│   └── image_fitting.py     # Test script (2D Gaussian fitting)
└── results/                 # Output directory (Docker volume mount)
    ├── training.gif          # Animated training progression
    ├── first_frame.png       # Iteration 0 snapshot
    └── final_frame.png       # Final iteration snapshot
```

## Rebuilding for Different GPUs

To target a different GPU architecture, set `TORCH_CUDA_ARCH_LIST` at build time:

```bash
# For Ampere (A100, RTX 3090)
docker build --build-arg TORCH_CUDA_ARCH_LIST="8.0" -t gsplat:ampere .

# For Hopper (H100)
docker build --build-arg TORCH_CUDA_ARCH_LIST="9.0" -t gsplat:hopper .
```

## Notes

- `--ipc=host` is recommended to avoid shared memory limits with large Gaussian counts
- CUDA extensions are pre-built during `docker build` (no JIT compilation at runtime)
- The GLM submodule (`gsplat/cuda/csrc/third_party/glm/`) must be populated before build

## Upstream

Based on [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) v1.5.3 (Apache-2.0 License).

## License

Apache-2.0 (same as upstream gsplat)
