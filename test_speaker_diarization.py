#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试说话人识别脚本
"""

import os
import subprocess
import sys

def test_speaker_diarization():
    """测试说话人识别功能"""
    print("🧪 开始测试说话人识别功能...")
    
    # 测试文件路径
    test_audio = "/home/jbj/openai/modle/funasr/speech_campplus_speaker-diarization_common/examples/2speakers_example.wav"
    script_path = "/home/jbj/openai/python/FunASR/speaker-audio.py"
    
    # 检查测试文件是否存在
    if not os.path.exists(test_audio):
        print(f"❌ 测试音频文件不存在: {test_audio}")
        return False
    
    if not os.path.exists(script_path):
        print(f"❌ 脚本文件不存在: {script_path}")
        return False
    
    print(f"✅ 测试文件存在: {test_audio}")
    print(f"✅ 脚本文件存在: {script_path}")
    
    # 测试1: 基本功能测试
    print("\n📋 测试1: 基本说话人识别功能")
    try:
        cmd = [
            "bash", "-c", 
            f"cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python speaker-audio.py {test_audio} --speakers 2"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ 基本功能测试通过")
            # 检查输出是否包含预期内容
            if "说话人0" in result.stdout and "说话人1" in result.stdout:
                print("✅ 输出格式正确")
            else:
                print("⚠️ 输出格式可能有问题")
        else:
            print(f"❌ 基本功能测试失败: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False
    
    # 测试2: 文件保存功能
    print("\n📋 测试2: 结果保存功能")
    output_file = "/home/jbj/openai/python/FunASR/test_output.txt"
    try:
        cmd = [
            "bash", "-c", 
            f"cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python speaker-audio.py {test_audio} --speakers 2 --output {output_file}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0 and os.path.exists(output_file):
            print("✅ 文件保存功能测试通过")
            # 检查文件内容
            with open(output_file, 'r', encoding='utf-8') as f:
                content = f.read()
                if "说话人0" in content and "说话人1" in content:
                    print("✅ 保存的文件内容正确")
                else:
                    print("⚠️ 保存的文件内容可能有问题")
            # 清理测试文件
            os.remove(output_file)
        else:
            print(f"❌ 文件保存功能测试失败: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 文件保存测试超时")
        return False
    except Exception as e:
        print(f"❌ 文件保存测试异常: {e}")
        return False
    
    # 测试3: 错误处理
    print("\n📋 测试3: 错误处理功能")
    try:
        cmd = [
            "bash", "-c", 
            f"cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python speaker-audio.py /nonexistent/file.wav"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0 and "音频文件不存在" in result.stderr:
            print("✅ 错误处理功能测试通过")
        else:
            print("⚠️ 错误处理可能有问题")
            
    except Exception as e:
        print(f"❌ 错误处理测试异常: {e}")
    
    print("\n🎉 所有测试完成!")
    return True

if __name__ == "__main__":
    success = test_speaker_diarization()
    sys.exit(0 if success else 1)
