#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FunASR WebSocket 实时语音识别系统启动脚本
==========================================

这个脚本可以同时启动WebSocket服务器和HTTP文件服务器

作者: AI Assistant
日期: 2024
"""

import os
import sys
import time
import signal
import argparse
import subprocess
import threading
from pathlib import Path

def print_header():
    """打印启动信息"""
    print("=" * 80)
    print("🎤 FunASR WebSocket 实时语音识别系统")
    print("=" * 80)
    print("🚀 正在启动系统组件...")
    print()

def start_websocket_server(model_path, output_dir, ws_host, ws_port):
    """启动WebSocket服务器"""
    print(f"🔄 启动WebSocket服务器 (ws://{ws_host}:{ws_port})...")
    
    cmd = [
        sys.executable, "websocket_server.py",
        "--model", model_path,
        "--output", output_dir,
        "--host", ws_host,
        "--port", str(ws_port)
    ]
    
    try:
        process = subprocess.Popen(cmd, cwd=Path(__file__).parent)
        print(f"✅ WebSocket服务器已启动 (PID: {process.pid})")
        return process
    except Exception as e:
        print(f"❌ WebSocket服务器启动失败: {e}")
        return None

def start_http_server(http_host, http_port):
    """启动HTTP文件服务器"""
    print(f"🔄 启动HTTP文件服务器 (http://{http_host}:{http_port})...")
    
    cmd = [
        sys.executable, "http_server.py",
        "--host", http_host,
        "--port", str(http_port)
    ]
    
    try:
        process = subprocess.Popen(cmd, cwd=Path(__file__).parent)
        print(f"✅ HTTP文件服务器已启动 (PID: {process.pid})")
        return process
    except Exception as e:
        print(f"❌ HTTP文件服务器启动失败: {e}")
        return None

def signal_handler(signum, frame, processes):
    """信号处理器"""
    print(f"\n🛑 接收到中断信号 ({signum})，正在停止所有服务...")
    
    for name, process in processes.items():
        if process and process.poll() is None:
            print(f"🔄 停止 {name}...")
            try:
                process.terminate()
                process.wait(timeout=5)
                print(f"✅ {name} 已停止")
            except subprocess.TimeoutExpired:
                print(f"⚠️  强制停止 {name}...")
                process.kill()
                process.wait()
                print(f"✅ {name} 已强制停止")
            except Exception as e:
                print(f"❌ 停止 {name} 时出错: {e}")
    
    print("👋 系统已完全停止")
    sys.exit(0)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="FunASR WebSocket 实时语音识别系统启动脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python start_system.py                                    # 使用默认配置
  python start_system.py -m /path/to/model                  # 指定模型路径
  python start_system.py --ws-port 8765 --http-port 8000   # 指定端口

启动后访问:
  - 前端界面: http://172.25.2.118:8000/index.html
  - WebSocket服务器: ws://172.25.2.118:8765

注意:
  - 确保模型路径正确
  - 确保端口未被占用
  - 按 Ctrl+C 停止所有服务
        """
    )

    parser.add_argument(
        '-m', '--model',
        type=str,
        default='/home/jbj/openai/modle/funasr/paraformer-zh-streaming',
        help='FunASR流式模型路径'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./output',
        help='输出文件目录'
    )

    parser.add_argument(
        '--ws-host',
        type=str,
        default='172.25.2.118',
        help='WebSocket服务器主机'
    )

    parser.add_argument(
        '--ws-port',
        type=int,
        default=8765,
        help='WebSocket服务器端口'
    )

    parser.add_argument(
        '--http-host',
        type=str,
        default='localhost',
        help='HTTP服务器主机'
    )

    parser.add_argument(
        '--http-port',
        type=int,
        default=8000,
        help='HTTP服务器端口'
    )

    parser.add_argument(
        '--no-http',
        action='store_true',
        help='不启动HTTP服务器'
    )

    args = parser.parse_args()

    # 打印启动信息
    print_header()

    # 存储进程
    processes = {}

    # 设置信号处理器
    signal.signal(signal.SIGINT, lambda s, f: signal_handler(s, f, processes))
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler(s, f, processes))

    try:
        # 启动WebSocket服务器
        # ws_process = start_websocket_server(
        #     args.model, args.output, args.ws_host, args.ws_port
        # )
        # if ws_process:
        #     processes['WebSocket服务器'] = ws_process
        # else:
        #     print("❌ WebSocket服务器启动失败，退出")
        #     return 1

        # # 等待WebSocket服务器启动
        # time.sleep(2)

        # 启动HTTP服务器（如果需要）
        if not args.no_http:
            http_process = start_http_server(args.http_host, args.http_port)
            if http_process:
                processes['HTTP文件服务器'] = http_process
            else:
                print("⚠️  HTTP文件服务器启动失败，但WebSocket服务器仍在运行")

        # 打印访问信息
        print("\n" + "=" * 80)
        print("🎉 系统启动完成！")
        print("=" * 80)
        print(f"🌐 WebSocket服务器: ws://{args.ws_host}:{args.ws_port}")
        if not args.no_http:
            print(f"📄 前端界面: http://{args.http_host}:{args.http_port}/index.html")
        print(f"📁 输出目录: {args.output}")
        print("💡 按 Ctrl+C 停止所有服务")
        print("=" * 80)

        # 监控进程状态
        while True:
            time.sleep(1)
            
            # 检查进程是否还在运行
            for name, process in list(processes.items()):
                if process.poll() is not None:
                    print(f"⚠️  {name} 意外停止")
                    del processes[name]
            
            # 如果所有进程都停止了，退出
            if not processes:
                print("❌ 所有服务都已停止")
                break

    except KeyboardInterrupt:
        pass  # 由信号处理器处理
    except Exception as e:
        print(f"❌ 系统错误: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
