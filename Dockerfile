# ── 基础镜像：PyTorch 官方 CUDA 镜像 ──────────────────────────────────────────
# 使用 CUDA 12.1 + cuDNN 8 + Ubuntu 22.04
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

# ── 设置工作目录 ───────────────────────────────────────────────────────────────
WORKDIR /workspace

# ── 安装系统依赖 ───────────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        # 用于 matplotlib 无头渲染
        libgl1-mesa-glx \
        libglib2.0-0 \
        # 调试工具
        tmux \
        htop \
    && rm -rf /var/lib/apt/lists/*

# ── 安装 Python 依赖 ───────────────────────────────────────────────────────────
# 先复制依赖文件（利用 Docker 层缓存，依赖未变时跳过此步）
COPY requirements.toml /workspace/requirements.toml

RUN pip install --no-cache-dir \
        "torchvision>=0.17.0" \
        "matplotlib>=3.8.0"

# ── 复制项目源码 ───────────────────────────────────────────────────────────────
COPY model.py  /workspace/model.py
COPY train.py  /workspace/train.py

# ── 创建输出目录（挂载点）─────────────────────────────────────────────────────
RUN mkdir -p /workspace/outputs /workspace/data

# ── 数据集缓存目录 & 输出目录建议以 volume 挂载 ───────────────────────────────
VOLUME ["/workspace/data", "/workspace/outputs"]

# ── 默认命令：直接启动训练 ────────────────────────────────────────────────────
CMD ["python", "train.py"]

# ── 使用说明 ────────────────────────────────────────────────────────────────────
# 构建镜像:
#   docker build -t vit-h-cifar10 .
#
# 启动训练（挂载 outputs 目录以持久化结果）:
#   docker run --gpus all \
#     -v $(pwd)/outputs:/workspace/outputs \
#     -v $(pwd)/data:/workspace/data \
#     vit-h-cifar10
