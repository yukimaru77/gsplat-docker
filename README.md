# gsplat-docker: Gaussian Splatting を Docker で動かす (ARM64 / Blackwell)

[gsplat](https://github.com/nerfstudio-project/gsplat) (v1.5.3) を ARM64 NVIDIA GPU (Grace Blackwell) 上で Docker のみで実行するためのセットアップです。

## クイックスタート

```bash
# ビルド
docker build -t gsplat-arm64:latest .

# 実行（結果は ./results/ に保存されます）
docker run --gpus all --ipc=host \
  -v $(pwd)/results:/app/results \
  gsplat-arm64:latest

# Docker Compose を使う場合
docker compose up
```

---

## 入力 / 出力の概要

### テスト: `image_fitting.py`

100,000個のランダムな3D Gaussianを、微分可能ラスタライゼーションを用いて2Dターゲット画像に1000イテレーションでフィッティングします。

### 入力

| 項目 | 説明 |
|------|------|
| **ターゲット画像** | 合成 256x256 RGB 画像（コード内で生成、外部ファイル不要） |
| **画像パターン** | 左上: 赤 `(1,0,0)`、右下: 青 `(0,0,1)`、その他: 白 `(1,1,1)` |
| **データ形式** | メモリ上の `torch.Tensor`、shape `(256, 256, 3)`、dtype `float32`、値域 `[0, 1]` |
| **カスタム画像** | `--img_path <パス>` で任意の `.png` / `.jpg` / `.bmp` ファイルを指定可能 |

### 出力

| ファイル | 形式 | 説明 |
|----------|------|------|
| `results/training.gif` | GIF89a, 256x256, 200フレーム | 学習過程のアニメーション（5イテレーションごと） |
| `results/first_frame.png` | PNG, 256x256, RGB | イテレーション0 — ランダム初期化（ぼやけた塊） |
| `results/final_frame.png` | PNG, 256x256, RGB | イテレーション995 — ターゲット画像とほぼ一致 |

### 実行結果

**イテレーション0（ランダム初期化） → イテレーション995（収束）**

| 初期フレーム | 最終フレーム | ターゲット |
|:------------:|:------------:|:----------:|
| ![first](results/first_frame.png) | ![final](results/final_frame.png) | 左上が赤、右下が青、その他は白 |

- **損失値 (MSE)**: 0.564 → 0.001
- **イテレーション数**: 1000
- **Gaussian数**: 100,000

---

## 前提条件

- Docker 29.3 以上 + Docker Compose v2
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- CUDA ドライバ >= 12.8 の NVIDIA GPU
- 動作確認環境: NVIDIA GB10 (Grace Blackwell, compute capability 12.0, ARM64)

## Docker イメージの詳細

| 項目 | 値 |
|------|-----|
| ベースイメージ | `nvcr.io/nvidia/pytorch:25.04-py3` |
| PyTorch | 2.7.0 |
| CUDA Toolkit | 12.8 |
| アーキテクチャ | aarch64 (ARM64) |
| CUDA arch ターゲット | sm_120 (Blackwell) |
| イメージサイズ | 約 35 GB |
| gsplat バージョン | 1.5.3 |

## カスタム実行

### 任意の画像をフィッティングする

```bash
docker run --gpus all --ipc=host \
  -v $(pwd)/results:/app/results \
  -v /path/to/your/image.png:/app/input.png \
  gsplat-arm64:latest \
  python examples/image_fitting.py --save_imgs --img_path /app/input.png
```

### パラメータを調整する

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

| パラメータ | デフォルト値 | 説明 |
|-----------|------------|------|
| `--height` | 256 | 画像の高さ（ピクセル） |
| `--width` | 256 | 画像の幅（ピクセル） |
| `--num_points` | 100000 | Gaussian の数 |
| `--iterations` | 1000 | 学習イテレーション数 |
| `--lr` | 0.01 | 学習率 |
| `--save_imgs` | False | 学習過程の GIF を保存する |
| `--img_path` | None | カスタムターゲット画像のパス（`.png`, `.jpg`, `.bmp`） |
| `--model_type` | `3dgs` | モデル種別: `3dgs` または `2dgs` |

## ファイル構成

```
gsplat-docker-project/
├── Dockerfile              # Docker ビルド定義（NGC PyTorch ベース）
├── docker-compose.yml      # GPU アクセス付き Compose 設定
├── .dockerignore            # ビルドコンテキストの除外設定
├── requirements.txt         # Python 依存パッケージ（バージョン固定）
├── setup.py                 # gsplat ビルドスクリプト
├── pyproject.toml           # ビルドシステム設定
├── gsplat/                  # gsplat ライブラリソース + CUDA カーネル
├── examples/
│   └── image_fitting.py     # テストスクリプト（2D Gaussian フィッティング）
└── results/                 # 出力ディレクトリ（Docker volume マウント）
    ├── training.gif          # 学習過程のアニメーション
    ├── first_frame.png       # イテレーション0 のスナップショット
    └── final_frame.png       # 最終イテレーションのスナップショット
```

## 別の GPU 向けにリビルドする

ビルド時に `TORCH_CUDA_ARCH_LIST` を設定して、異なる GPU アーキテクチャに対応できます:

```bash
# Ampere (A100, RTX 3090) 向け
docker build --build-arg TORCH_CUDA_ARCH_LIST="8.0" -t gsplat:ampere .

# Hopper (H100) 向け
docker build --build-arg TORCH_CUDA_ARCH_LIST="9.0" -t gsplat:hopper .
```

## 注意事項

- `--ipc=host` は、大量の Gaussian を扱う際の共有メモリ制限を回避するために推奨されます
- CUDA 拡張は `docker build` 時に事前コンパイルされます（実行時の JIT コンパイルは不要）
- GLM サブモジュール (`gsplat/cuda/csrc/third_party/glm/`) がビルド前に展開されている必要があります

## 上流リポジトリ

[nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) v1.5.3 (Apache-2.0 ライセンス) をベースにしています。

## ライセンス

Apache-2.0（上流の gsplat と同一）
