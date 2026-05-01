# syntax=docker/dockerfile:1
# gsplat ARM64 Dockerfile
# Base: nvcr.io/nvidia/pytorch:25.04-py3
# Reason: Official PyTorch ARM64 CUDA wheels are not available on PyPI.
# NGC 25.04 ships pre-built PyTorch 2.7 + CUDA for aarch64 with Blackwell (sm_120) support.
#
# Target GPU: NVIDIA GB10 (Grace Blackwell), compute capability 12.0/12.1 (sm_120)

FROM nvcr.io/nvidia/pytorch:25.04-py3

# Environment
ENV TZ=UTC \
    PYTHONIOENCODING=utf-8 \
    DEBIAN_FRONTEND=noninteractive \
    MAX_JOBS=4 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    CUDA_HOME=/usr/local/cuda

WORKDIR /app

# System deps: ninja (build), gcc/g++ for CUDA extension compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
        ninja-build \
        gcc \
        g++ \
        cmake \
        git \
        tzdata \
    && rm -rf /var/lib/apt/lists/*

# Layer-cache-optimized: install Python deps before copying app source
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy gsplat source and pre-build CUDA extensions
COPY gsplat/ /app/gsplat/
COPY setup.py /app/setup.py
COPY pyproject.toml /app/pyproject.toml
COPY MANIFEST.in /app/MANIFEST.in

# Pre-build gsplat CUDA extensions for Blackwell sm_120 (avoids JIT compilation at runtime)
RUN pip install --no-cache-dir --no-build-isolation .

# Copy examples
COPY examples/ /app/examples/

# Output volume hint
VOLUME ["/app/results"]

# Default: run image_fitting with save_imgs
CMD ["python", "examples/image_fitting.py", "--save_imgs"]
