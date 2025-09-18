# =============================================================================
# FunASR 实时语音识别与会议总结系统 Dockerfile
# =============================================================================
# 基于 Python 3.8 的 FunASR 系统容器化配置
# 支持 CPU 和 GPU 环境
# =============================================================================

# 使用官方 Python 3.8 镜像作为基础镜像
FROM python:3.8-slim

# 设置维护者信息
LABEL maintainer="FunASR Team"
LABEL description="FunASR Real-time Speech Recognition & Meeting Summary System"
LABEL version="1.0.0"

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    # 基础工具
    curl \
    wget \
    git \
    vim \
    # 音频处理依赖
    ffmpeg \
    libsndfile1 \
    libasound2-dev \
    portaudio19-dev \
    # 编译工具
    build-essential \
    cmake \
    pkg-config \
    # 清理缓存
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 升级 pip
RUN pip install --no-cache-dir --upgrade pip

# 复制依赖文件
COPY requirements.txt .
COPY webstream/requirements.txt ./webstream/

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r webstream/requirements.txt

# 复制项目文件
COPY . .

# 创建必要的目录
RUN mkdir -p /app/models \
    && mkdir -p /app/output \
    && mkdir -p /app/logs \
    && mkdir -p /app/temp

# 设置权限
RUN chmod +x start.sh

# 创建非 root 用户
RUN groupadd -r funasr && useradd -r -g funasr funasr
RUN chown -R funasr:funasr /app
USER funasr

# 暴露端口
EXPOSE 8765

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8765/health || exit 1

# 设置启动命令
CMD ["python", "webstream/websocket_server.py", "--host", "0.0.0.0", "--port", "8765"]

# =============================================================================
# 构建和运行说明
# =============================================================================
# 
# 构建镜像:
#   docker build -t funasr-server .
# 
# 运行容器:
#   docker run -d \
#     --name funasr-server \
#     -p 8765:8765 \
#     -v /path/to/models:/app/models \
#     -v /path/to/output:/app/output \
#     funasr-server
# 
# 开发模式运行:
#   docker run -it \
#     --name funasr-dev \
#     -p 8765:8765 \
#     -v $(pwd):/app \
#     -v /path/to/models:/app/models \
#     funasr-server bash
# 
# =============================================================================
