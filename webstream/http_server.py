#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的HTTP服务器
用于提供前端HTML/JavaScript文件

作者: AI Assistant
日期: 2024
"""

import os
import sys
import argparse
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CORSHTTPRequestHandler(SimpleHTTPRequestHandler):
    """支持CORS的HTTP请求处理器"""
    
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
    
    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="简单的HTTP服务器，用于提供前端文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python http_server.py                    # 使用默认配置 (端口8000)
  python http_server.py --port 8080       # 指定端口
  python http_server.py --host 0.0.0.0    # 允许外部访问

注意:
  - 服务器将提供当前目录下的所有文件
  - 访问 http://localhost:8000 查看前端界面
  - 按 Ctrl+C 停止服务器
        """
    )

    parser.add_argument(
        '--host',
        type=str,
        default='localhost',
        help='HTTP服务器主机 (默认: localhost)'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=8000,
        help='HTTP服务器端口 (默认: 8000)'
    )

    args = parser.parse_args()

    # 切换到脚本所在目录
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    try:
        # 创建HTTP服务器
        server = HTTPServer((args.host, args.port), CORSHTTPRequestHandler)
        
        print("=" * 60)
        print("🌐 HTTP 文件服务器")
        print("=" * 60)
        print(f"📁 服务目录: {script_dir}")
        print(f"🌐 服务器地址: http://{args.host}:{args.port}")
        print(f"📄 前端界面: http://{args.host}:{args.port}/index.html")
        print("💡 按 Ctrl+C 停止服务器")
        print("=" * 60)
        
        logger.info(f"HTTP服务器启动: http://{args.host}:{args.port}")
        
        # 启动服务器
        server.serve_forever()
        
    except KeyboardInterrupt:
        logger.info("用户中断")
        print("\n👋 服务器已停止")
    except Exception as e:
        logger.error(f"服务器错误: {e}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
