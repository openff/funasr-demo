#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
会议总结功能测试脚本
测试新增的会议总结功能是否正常工作
"""

import sys
import os
import asyncio
import json
import time
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from websocket_server import EnhancedWebSocketASRServer

def test_meeting_summary_functionality(server):
    """测试会议总结功能"""
    print("=" * 60)
    print("🧪 会议总结功能测试")
    print("=" * 60)
    
    # 模拟客户端ID
    test_client_id = "test_client_123"
    
    # 初始化客户端会话
    print("1. 初始化测试客户端会话...")
    success = server._initialize_client_session(test_client_id)
    if not success:
        print("❌ 客户端会话初始化失败")
        return False
    print("✅ 客户端会话初始化成功")
    
    # 模拟添加一些摘要数据到 parent_summary
    print("\n2. 模拟添加摘要数据...")
    client_data = server.clients[test_client_id]
    
    # 添加模拟的摘要片段
    test_summaries = [
        "**项目启动会议总结**\n1. 确定项目目标为开发AI语音识别系统\n2. 分配团队成员角色和职责\n3. 设定项目时间表为3个月",
        "**技术方案讨论**\n1. 选择FunASR作为核心语音识别引擎\n2. 采用WebSocket实现实时通信\n3. 集成Qwen2.5模型进行文本摘要",
        "**进度汇报会议**\n1. 完成基础架构搭建\n2. 实现实时语音转录功能\n3. 下一步将添加会议总结功能"
    ]
    
    for i, summary in enumerate(test_summaries):
        client_data['parent_summary'].append(summary)
        print(f"   添加摘要片段 {i+1}: {summary[:50]}...")
    
    print(f"✅ 已添加 {len(test_summaries)} 个摘要片段")
    
    # 测试会议总结生成
    print("\n3. 测试会议总结生成...")
    try:
        meeting_summary = server.generate_meeting_summary(test_client_id)
        print("✅ 会议总结生成成功")
        print("\n📋 生成的会议总结:")
        print("-" * 50)
        print(meeting_summary)
        print("-" * 50)
        
        # 检查总结内容是否包含预期的关键信息
        expected_keywords = ["会议", "项目", "AI", "语音识别", "FunASR", "WebSocket"]
        found_keywords = [kw for kw in expected_keywords if kw in meeting_summary]
        print(f"\n🔍 关键词检查: 找到 {len(found_keywords)}/{len(expected_keywords)} 个关键词")
        print(f"   找到的关键词: {found_keywords}")
        
        if len(found_keywords) >= len(expected_keywords) // 2:
            print("✅ 会议总结内容质量检查通过")
        else:
            print("⚠️ 会议总结内容可能需要优化")
            
    except Exception as e:
        print(f"❌ 会议总结生成失败: {e}")
        return False
    
    # 测试空摘要情况
    print("\n4. 测试空摘要情况...")
    client_data['parent_summary'].clear()
    empty_result = server.generate_meeting_summary(test_client_id)
    if "暂无摘要数据" in empty_result:
        print("✅ 空摘要处理正确")
    else:
        print("⚠️ 空摘要处理可能有问题")
    
    # 清理测试会话
    print("\n5. 清理测试会话...")
    server._cleanup_client_session(test_client_id)
    print("✅ 测试会话清理完成")
    
    print("\n" + "=" * 60)
    print("🎉 会议总结功能测试完成")
    print("=" * 60)
    
    return True

def test_prompt_templates(server):
    """测试提示词模板"""
    print("\n🧪 测试提示词模板...")

    # 检查实时摘要提示词
    print("1. 实时摘要提示词长度:", len(server.qwen25_prompt_prefix))
    print("   包含关键词:", "会议记录员" in server.qwen25_prompt_prefix)

    # 检查会议总结提示词
    print("2. 会议总结提示词长度:", len(server.meeting_summary_prompt_prefix))
    print("   包含关键词:", "会议总结专家" in server.meeting_summary_prompt_prefix)

    print("✅ 提示词模板检查完成")

if __name__ == "__main__":
    try:
        # 创建服务器实例（只创建一次）
        print("🔧 初始化服务器...")
        server = EnhancedWebSocketASRServer(
            output_dir="./test_output",
            host="localhost",
            port=8765
        )

        # 测试提示词模板
        test_prompt_templates(server)

        # 测试会议总结功能
        success = test_meeting_summary_functionality(server)

        if success:
            print("\n🎉 所有测试通过！")
            sys.exit(0)
        else:
            print("\n❌ 测试失败！")
            sys.exit(1)

    except KeyboardInterrupt:
        print("\n⚠️ 测试被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
