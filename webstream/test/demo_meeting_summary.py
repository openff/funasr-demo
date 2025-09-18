#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
会议总结功能演示脚本
展示如何使用新增的会议总结功能
"""

import asyncio
import json
import websockets
import time
from datetime import datetime

class MeetingSummaryDemo:
    def __init__(self, server_url="ws://172.25.2.118:8765"):
        self.server_url = server_url
        self.websocket = None
        self.is_connected = False
        
    async def connect(self):
        """连接到WebSocket服务器"""
        try:
            print(f"🔄 正在连接到服务器: {self.server_url}")
            self.websocket = await websockets.connect(self.server_url)
            self.is_connected = True
            print("✅ 连接成功")
            
            # 监听服务器消息
            asyncio.create_task(self.listen_messages())
            
        except Exception as e:
            print(f"❌ 连接失败: {e}")
            return False
        return True
    
    async def listen_messages(self):
        """监听服务器消息"""
        try:
            async for message in self.websocket:
                data = json.loads(message)
                await self.handle_message(data)
        except websockets.exceptions.ConnectionClosed:
            print("🔴 连接已断开")
            self.is_connected = False
        except Exception as e:
            print(f"❌ 消息处理错误: {e}")
    
    async def handle_message(self, data):
        """处理服务器消息"""
        msg_type = data.get("type")
        
        if msg_type == "connection_established":
            print(f"🟢 服务器确认连接: {data.get('message')}")
            
        elif msg_type == "summary_result":
            print("\n📊 收到阶段性摘要:")
            print("-" * 50)
            print(data.get("summary", ""))
            print("-" * 50)
            
        elif msg_type == "meeting_summary_result":
            print("\n📋 收到会议总结报告:")
            print("=" * 60)
            print(data.get("meeting_summary", ""))
            print("=" * 60)
            
        elif msg_type == "error":
            print(f"❌ 服务器错误: {data.get('message')}")
    
    async def request_summary(self):
        """请求生成阶段性摘要"""
        if not self.is_connected:
            print("❌ 未连接到服务器")
            return
            
        message = {
            "type": "request_summary",
            "timestamp": datetime.now().isoformat()
        }
        
        await self.websocket.send(json.dumps(message))
        print("📤 已请求生成阶段性摘要...")
    
    async def request_meeting_summary(self):
        """请求生成会议总结"""
        if not self.is_connected:
            print("❌ 未连接到服务器")
            return
            
        message = {
            "type": "request_meeting_summary",
            "timestamp": datetime.now().isoformat()
        }
        
        await self.websocket.send(json.dumps(message))
        print("📤 已请求生成会议总结...")
    
    async def simulate_conversation(self):
        """模拟对话过程"""
        print("\n🎭 开始模拟会议对话过程...")
        
        # 模拟对话片段
        conversations = [
            "大家好，今天我们来讨论新项目的启动事宜。首先确定项目目标是开发一个AI语音识别系统。",
            "项目团队分工如下：张三担任项目经理，李四负责算法开发，王五负责前端界面。",
            "技术方案方面，我们决定使用FunASR作为核心引擎，采用WebSocket实现实时通信。",
            "时间安排上，预计整个项目周期为3个月，分为三个阶段进行。",
            "第一阶段完成基础架构，第二阶段实现核心功能，第三阶段进行测试和优化。"
        ]
        
        for i, conv in enumerate(conversations, 1):
            print(f"\n💬 模拟对话片段 {i}: {conv}")
            
            # 模拟添加文本到accumulated_text（实际使用中这是通过语音识别自动完成的）
            # 这里我们直接请求摘要来模拟积累过程
            await self.request_summary()
            
            # 等待摘要生成
            await asyncio.sleep(3)
        
        print("\n✅ 对话模拟完成")
    
    async def demo_workflow(self):
        """演示完整的工作流程"""
        print("=" * 60)
        print("🎤 会议总结功能演示")
        print("=" * 60)
        
        # 1. 连接服务器
        if not await self.connect():
            return
        
        # 等待连接稳定
        await asyncio.sleep(2)
        
        # 2. 模拟会议对话过程
        await self.simulate_conversation()
        
        # 3. 生成最终的会议总结
        print("\n🎯 生成最终会议总结...")
        await self.request_meeting_summary()
        
        # 等待会议总结生成
        await asyncio.sleep(10)
        
        print("\n✅ 演示完成！")
        print("\n📝 说明:")
        print("1. 在实际使用中，对话内容通过语音识别自动获取")
        print("2. 可以在会议过程中多次生成阶段性摘要")
        print("3. 会议结束后生成完整的会议总结报告")
        print("4. 所有结果都会自动保存到文件")
    
    async def close(self):
        """关闭连接"""
        if self.websocket:
            await self.websocket.close()
            print("🔴 连接已关闭")

async def main():
    """主函数"""
    demo = MeetingSummaryDemo()
    
    try:
        await demo.demo_workflow()
    except KeyboardInterrupt:
        print("\n⚠️ 演示被用户中断")
    except Exception as e:
        print(f"\n❌ 演示过程中发生错误: {e}")
    finally:
        await demo.close()

if __name__ == "__main__":
    print("🚀 启动会议总结功能演示...")
    print("📋 注意：请确保WebSocket服务器已启动")
    print("   启动命令: python websocket_server.py")
    print()
    
    # 检查是否要继续
    try:
        input("按 Enter 键开始演示，或 Ctrl+C 退出...")
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 演示已取消")
