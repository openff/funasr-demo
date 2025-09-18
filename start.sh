#!/bin/bash

# =============================================================================
# FunASR 实时语音识别与会议总结系统启动脚本
# =============================================================================
# 此脚本用于快速启动 FunASR 系统
# 使用方法: ./start.sh [选项]
# =============================================================================

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBSTREAM_DIR="$PROJECT_ROOT/webstream"

# 默认配置
DEFAULT_HOST="172.25.2.118"
DEFAULT_PORT="8765"
DEFAULT_DEVICE="cpu"

# 函数定义
print_banner() {
    echo -e "${BLUE}"
    echo "=================================================================="
    echo "    FunASR 实时语音识别与会议总结系统"
    echo "    Real-time Speech Recognition & Meeting Summary System"
    echo "=================================================================="
    echo -e "${NC}"
}

print_help() {
    echo "使用方法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help              显示此帮助信息"
    echo "  -c, --check             检查环境和依赖"
    echo "  -s, --start             启动服务器 (默认)"
    echo "  -t, --test              运行测试"
    echo "  -d, --demo              运行演示"
    echo "  --host HOST             指定服务器地址 (默认: $DEFAULT_HOST)"
    echo "  --port PORT             指定服务器端口 (默认: $DEFAULT_PORT)"
    echo "  --device DEVICE         指定设备类型 (默认: $DEFAULT_DEVICE)"
    echo "  --install               安装依赖"
    echo ""
    echo "示例:"
    echo "  $0                      # 启动服务器"
    echo "  $0 --check              # 检查环境"
    echo "  $0 --host 0.0.0.0       # 在所有接口上启动"
    echo "  $0 --test               # 运行测试"
}

check_python() {
    echo -e "${BLUE}检查 Python 环境...${NC}"
    
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}❌ Python3 未安装${NC}"
        exit 1
    fi
    
    python_version=$(python3 --version | cut -d' ' -f2)
    echo -e "${GREEN}✅ Python 版本: $python_version${NC}"
    
    # 检查 Python 版本是否 >= 3.8
    if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
        echo -e "${GREEN}✅ Python 版本满足要求 (>= 3.8)${NC}"
    else
        echo -e "${RED}❌ Python 版本过低，需要 3.8 或更高版本${NC}"
        exit 1
    fi
}

check_dependencies() {
    echo -e "${BLUE}检查依赖包...${NC}"
    
    # 检查核心依赖
    required_packages=("numpy" "websockets" "funasr")
    missing_packages=()
    
    for package in "${required_packages[@]}"; do
        if python3 -c "import $package" 2>/dev/null; then
            echo -e "${GREEN}✅ $package${NC}"
        else
            echo -e "${RED}❌ $package${NC}"
            missing_packages+=("$package")
        fi
    done
    
    if [ ${#missing_packages[@]} -gt 0 ]; then
        echo -e "${YELLOW}⚠️  发现缺失的依赖包: ${missing_packages[*]}${NC}"
        echo -e "${YELLOW}请运行: $0 --install${NC}"
        return 1
    fi
    
    echo -e "${GREEN}✅ 所有依赖包已安装${NC}"
    return 0
}

check_models() {
    echo -e "${BLUE}检查模型文件...${NC}"
    
    # 模型路径配置
    MODEL_BASE="/home/jbj/openai/modle"
    
    models=(
        "$MODEL_BASE/funasr/paraformer-zh-streaming"
        "$MODEL_BASE/funasr/fsmn-vad"
        "$MODEL_BASE/funasr/ct-punc"
        "$MODEL_BASE/funasr/speech_campplus_speaker-diarization_common"
        "$MODEL_BASE/txtModle/Qwen2.5-1.5B-Instruct"
    )
    
    missing_models=()
    
    for model in "${models[@]}"; do
        if [ -d "$model" ]; then
            echo -e "${GREEN}✅ $(basename $model)${NC}"
        else
            echo -e "${RED}❌ $(basename $model)${NC}"
            missing_models+=("$model")
        fi
    done
    
    if [ ${#missing_models[@]} -gt 0 ]; then
        echo -e "${YELLOW}⚠️  发现缺失的模型文件:${NC}"
        for model in "${missing_models[@]}"; do
            echo -e "${YELLOW}   - $model${NC}"
        done
        echo -e "${YELLOW}请确保模型文件已正确下载和配置${NC}"
        return 1
    fi
    
    echo -e "${GREEN}✅ 所有模型文件已就绪${NC}"
    return 0
}

check_environment() {
    echo -e "${BLUE}环境检查开始...${NC}"
    echo ""
    
    check_python
    echo ""
    
    if check_dependencies; then
        echo ""
    else
        echo ""
        echo -e "${YELLOW}依赖检查失败，但继续检查模型...${NC}"
        echo ""
    fi
    
    if check_models; then
        echo ""
        echo -e "${GREEN}🎉 环境检查完成，系统就绪！${NC}"
        return 0
    else
        echo ""
        echo -e "${RED}❌ 环境检查失败${NC}"
        return 1
    fi
}

install_dependencies() {
    echo -e "${BLUE}安装依赖包...${NC}"
    
    # 检查是否在虚拟环境中
    if [[ "$VIRTUAL_ENV" != "" ]]; then
        echo -e "${GREEN}✅ 检测到虚拟环境: $VIRTUAL_ENV${NC}"
    else
        echo -e "${YELLOW}⚠️  建议在虚拟环境中安装依赖${NC}"
        echo -e "${YELLOW}创建虚拟环境: python3 -m venv funasr-venv${NC}"
        echo -e "${YELLOW}激活虚拟环境: source funasr-venv/bin/activate${NC}"
        echo ""
        read -p "是否继续在当前环境中安装？(y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
    
    echo -e "${BLUE}安装核心依赖...${NC}"
    pip install -r "$PROJECT_ROOT/requirements.txt"
    
    echo -e "${BLUE}安装 WebSocket 服务依赖...${NC}"
    pip install -r "$WEBSTREAM_DIR/requirements.txt"
    
    echo -e "${GREEN}✅ 依赖安装完成${NC}"
}

start_server() {
    local host=${1:-$DEFAULT_HOST}
    local port=${2:-$DEFAULT_PORT}
    local device=${3:-$DEFAULT_DEVICE}
    
    echo -e "${BLUE}启动 FunASR 服务器...${NC}"
    echo -e "${BLUE}服务器地址: $host:$port${NC}"
    echo -e "${BLUE}设备类型: $device${NC}"
    echo ""
    
    # 检查端口是否被占用
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null; then
        echo -e "${RED}❌ 端口 $port 已被占用${NC}"
        echo -e "${YELLOW}请使用其他端口或停止占用该端口的进程${NC}"
        exit 1
    fi
    
    # 切换到 webstream 目录
    cd "$WEBSTREAM_DIR"
    
    # 启动服务器
    echo -e "${GREEN}🚀 启动服务器...${NC}"
    echo -e "${YELLOW}按 Ctrl+C 停止服务器${NC}"
    echo ""
    
    python3 websocket_server.py --host "$host" --port "$port" --device "$device"
}

run_tests() {
    echo -e "${BLUE}运行测试...${NC}"
    
    cd "$WEBSTREAM_DIR"
    
    if [ -f "test/test_meeting_summary.py" ]; then
        echo -e "${BLUE}运行会议总结功能测试...${NC}"
        python3 test/test_meeting_summary.py
    fi
    
    echo -e "${GREEN}✅ 测试完成${NC}"
}

run_demo() {
    echo -e "${BLUE}运行演示...${NC}"
    
    cd "$WEBSTREAM_DIR"
    
    if [ -f "test/demo_meeting_summary.py" ]; then
        echo -e "${BLUE}运行会议总结演示...${NC}"
        python3 test/demo_meeting_summary.py
    fi
    
    echo -e "${GREEN}✅ 演示完成${NC}"
}

# 主程序
main() {
    print_banner
    
    # 解析命令行参数
    local action="start"
    local host="$DEFAULT_HOST"
    local port="$DEFAULT_PORT"
    local device="$DEFAULT_DEVICE"
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                print_help
                exit 0
                ;;
            -c|--check)
                action="check"
                shift
                ;;
            -s|--start)
                action="start"
                shift
                ;;
            -t|--test)
                action="test"
                shift
                ;;
            -d|--demo)
                action="demo"
                shift
                ;;
            --install)
                action="install"
                shift
                ;;
            --host)
                host="$2"
                shift 2
                ;;
            --port)
                port="$2"
                shift 2
                ;;
            --device)
                device="$2"
                shift 2
                ;;
            *)
                echo -e "${RED}未知选项: $1${NC}"
                print_help
                exit 1
                ;;
        esac
    done
    
    # 执行相应的操作
    case $action in
        check)
            check_environment
            ;;
        start)
            start_server "$host" "$port" "$device"
            ;;
        test)
            run_tests
            ;;
        demo)
            run_demo
            ;;
        install)
            install_dependencies
            ;;
        *)
            echo -e "${RED}未知操作: $action${NC}"
            exit 1
            ;;
    esac
}

# 运行主程序
main "$@"
