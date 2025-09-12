#!/bin/bash

# 增强WebSocket服务器启动脚本
# 启动集成VAD、说话人识别、CT和摘要功能的服务器



echo "🚀 启动增强的FunASR WebSocket服务器"
echo "=================================="

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "❌ 错误: 未找到Python3"
    exit 1
fi

# 检查必要的依赖
echo "📦 检查依赖包..."
python3 -c "import numpy, websockets, funasr" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 错误: 缺少必要的依赖包"
    echo "请运行: pip install numpy websockets funasr modelscope"
    exit 1
fi

# 设置默认参数
ASR_MODEL="/home/jbj/openai/modle/funasr/paraformer-zh-streaming"
VAD_MODEL="/home/jbj/openai/modle/funasr/fsmn-vad"
PUNC_MODEL="/home/jbj/openai/modle/funasr/ct-punc"
SPEAKER_MODEL="/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common"
OUTPUT_DIR="./output"
HOST="172.25.2.118"
PORT="8765"
DEVICE="cpu"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --asr-model)
            ASR_MODEL="$2"
            shift 2
            ;;
        --vad-model)
            VAD_MODEL="$2"
            shift 2
            ;;
        --punc-model)
            PUNC_MODEL="$2"
            shift 2
            ;;
        --speaker-model)
            SPEAKER_MODEL="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --help)
            echo "使用方法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --asr-model PATH      ASR模型路径"
            echo "  --vad-model PATH      VAD模型路径"
            echo "  --punc-model PATH     标点预测模型路径"
            echo "  --speaker-model PATH  说话人识别模型路径"
            echo "  --output DIR          输出目录"
            echo "  --host HOST           服务器主机"
            echo "  --port PORT           服务器端口"
            echo "  --device DEVICE       计算设备 (cpu/cuda)"
            echo "  --help                显示此帮助信息"
            exit 0
            ;;
        *)
            echo "❌ 未知参数: $1"
            echo "使用 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 检查模型文件
echo "🔍 检查模型文件..."
if [ ! -d "$ASR_MODEL" ]; then
    echo "⚠️  警告: ASR模型路径不存在: $ASR_MODEL"
fi

if [ ! -d "$VAD_MODEL" ]; then
    echo "⚠️  警告: VAD模型路径不存在: $VAD_MODEL"
fi

if [ ! -d "$PUNC_MODEL" ]; then
    echo "⚠️  警告: 标点预测模型路径不存在: $PUNC_MODEL"
fi

if [ ! -d "$SPEAKER_MODEL" ]; then
    echo "⚠️  警告: 说话人识别模型路径不存在: $SPEAKER_MODEL"
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 显示配置信息
echo ""
echo "📋 服务器配置:"
echo "  ASR模型: $ASR_MODEL"
echo "  VAD模型: $VAD_MODEL"
echo "  标点模型: $PUNC_MODEL"
echo "  说话人模型: $SPEAKER_MODEL"
echo "  输出目录: $OUTPUT_DIR"
echo "  服务器地址: $HOST:$PORT"
echo "  计算设备: $DEVICE"
echo ""

# 启动服务器
echo "🎯 启动服务器..."
python3 websocket_server.py \
    --asr-model "$ASR_MODEL" \
    --vad-model "$VAD_MODEL" \
    --punc-model "$PUNC_MODEL" \
    --speaker-model "$SPEAKER_MODEL" \
    --output "$OUTPUT_DIR" \
    --host "$HOST" \
    --port "$PORT" \
    --device "$DEVICE"

echo ""
echo "👋 服务器已停止"
