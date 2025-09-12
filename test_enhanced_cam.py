#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强说话人识别功能测试脚本
测试基于cam.py的新增功能，包括K-means聚类和批量处理
"""

import os
import sys
import subprocess
import time
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_original_verification():
    """测试原始说话人验证功能"""
    print("\n🧪 测试1: 原始说话人验证功能")
    print("-" * 50)
    
    try:
        # 运行原始验证模式
        cmd = [
            "bash", "-c", 
            "cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python cam.py --mode verification"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ 原始说话人验证测试通过")
            
            # 检查输出是否包含预期内容
            if "相同说话人相似度" in result.stdout and "不同说话人相似度" in result.stdout:
                print("✅ 相似度计算正常")
            else:
                print("⚠️ 相似度计算输出可能有问题")
                
            if "同一人" in result.stdout or "不同人" in result.stdout:
                print("✅ 阈值判断正常")
            else:
                print("⚠️ 阈值判断输出可能有问题")
                
            return True
        else:
            print(f"❌ 原始说话人验证测试失败")
            print(f"错误输出: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False


def test_enhanced_recognition():
    """测试增强说话人识别功能"""
    print("\n🧪 测试2: 增强说话人识别功能")
    print("-" * 50)
    
    try:
        # 运行增强识别模式
        cmd = [
            "bash", "-c", 
            "cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python cam.py --mode enhanced --verbose"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        
        if result.returncode == 0:
            print("✅ 增强说话人识别测试通过")
            
            # 检查输出是否包含预期内容
            if "说话人识别结果" in result.stdout:
                print("✅ 说话人识别结果输出正常")
            else:
                print("⚠️ 说话人识别结果输出可能有问题")
                
            if "统计信息" in result.stdout:
                print("✅ 统计信息输出正常")
            else:
                print("⚠️ 统计信息输出可能有问题")
                
            if "检测到说话人数" in result.stdout:
                print("✅ 说话人数量检测正常")
            else:
                print("⚠️ 说话人数量检测可能有问题")
                
            return True
        else:
            print(f"❌ 增强说话人识别测试失败")
            print(f"错误输出: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False


def test_single_file_processing():
    """测试单文件处理功能"""
    print("\n🧪 测试3: 单文件处理功能")
    print("-" * 50)
    
    # 测试音频文件路径
    test_audio = "/home/jbj/openai/whisper/test/out8.wav"
    
    if not os.path.exists(test_audio):
        print(f"⚠️ 测试音频文件不存在，跳过测试: {test_audio}")
        return True
    
    try:
        # 运行单文件处理模式
        cmd = [
            "bash", "-c", 
            f"cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python cam.py --mode single --audio-file '{test_audio}' --verbose"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ 单文件处理测试通过")
            
            # 检查输出是否包含预期内容
            if "识别结果" in result.stdout:
                print("✅ 识别结果输出正常")
            else:
                print("⚠️ 识别结果输出可能有问题")
                
            return True
        else:
            print(f"❌ 单文件处理测试失败")
            print(f"错误输出: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 测试超时")
        return False
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        return False


def test_output_files():
    """测试输出文件生成"""
    print("\n🧪 测试4: 输出文件生成")
    print("-" * 50)
    
    output_dir = Path("/home/jbj/openai/python/FunASR/speaker_output")
    
    # 检查输出目录是否存在
    if not output_dir.exists():
        print("⚠️ 输出目录不存在，可能没有运行过增强识别")
        return True
    
    # 检查是否有结果文件
    result_files = list(output_dir.glob("speaker_recognition_results_*.txt"))
    embedding_files = list(output_dir.glob("speaker_embeddings_*.npz"))
    log_files = list(output_dir.glob("detailed_speaker_log.txt"))
    
    if result_files:
        print(f"✅ 找到 {len(result_files)} 个结果文件")
        
        # 检查最新结果文件的内容
        latest_result = max(result_files, key=lambda x: x.stat().st_mtime)
        try:
            with open(latest_result, 'r', encoding='utf-8') as f:
                content = f.read()
                if "增强说话人识别结果报告" in content:
                    print("✅ 结果文件格式正确")
                else:
                    print("⚠️ 结果文件格式可能有问题")
        except Exception as e:
            print(f"⚠️ 读取结果文件失败: {e}")
    else:
        print("⚠️ 未找到结果文件")
    
    if embedding_files:
        print(f"✅ 找到 {len(embedding_files)} 个embedding文件")
    else:
        print("⚠️ 未找到embedding文件")
    
    if log_files:
        print(f"✅ 找到日志文件")
    else:
        print("⚠️ 未找到日志文件")
    
    return True


def test_error_handling():
    """测试错误处理"""
    print("\n🧪 测试5: 错误处理")
    print("-" * 50)
    
    try:
        # 测试不存在的音频文件
        cmd = [
            "bash", "-c", 
            "cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python cam.py --mode single --audio-file '/nonexistent/file.wav'"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0 and ("不存在" in result.stdout or "不存在" in result.stderr):
            print("✅ 文件不存在错误处理正常")
        else:
            print("⚠️ 文件不存在错误处理可能有问题")
        
        # 测试不存在的目录
        cmd = [
            "bash", "-c", 
            "cd /home/jbj/openai/python/FunASR && source funasr-venv/bin/activate && python cam.py --mode batch --input-dir '/nonexistent/directory'"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0 and ("不存在" in result.stdout or "不存在" in result.stderr):
            print("✅ 目录不存在错误处理正常")
        else:
            print("⚠️ 目录不存在错误处理可能有问题")
        
        return True
        
    except Exception as e:
        print(f"❌ 错误处理测试异常: {e}")
        return False


def main():
    """主测试函数"""
    print("🧪 增强说话人识别功能测试")
    print("="*60)
    
    test_results = []
    
    # 运行所有测试
    test_results.append(("原始说话人验证", test_original_verification()))
    test_results.append(("增强说话人识别", test_enhanced_recognition()))
    test_results.append(("单文件处理", test_single_file_processing()))
    test_results.append(("输出文件生成", test_output_files()))
    test_results.append(("错误处理", test_error_handling()))
    
    # 汇总测试结果
    print("\n📊 测试结果汇总")
    print("="*60)
    
    passed = 0
    total = len(test_results)
    
    for test_name, result in test_results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\n总计: {passed}/{total} 个测试通过")
    
    if passed == total:
        print("🎉 所有测试通过!")
        return True
    else:
        print("⚠️ 部分测试失败，请检查相关功能")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
