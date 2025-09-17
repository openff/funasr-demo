#!/usr/bin/env python3
"""
Qwen2.5-1.5B-Instruct 流式输出使用示例
演示如何实现实时文本生成
"""

import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 添加父目录到路径，以便导入主程序的函数
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def setup_model():
    """加载模型和分词器"""
    model_name = "/home/jbj/openai/modle/txtModle/Qwen2.5-1.5B-Instruct"
    
    print("🔄 正在加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
        use_cache=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model.eval()
    
    print("✅ 模型加载完成")
    return model, tokenizer

def stream_chat(model, tokenizer, prompt: str):
    """
    流式对话函数 - 实时显示生成的文本
    """
    try:
        from transformers import TextIteratorStreamer
        import threading
        
        # 准备输入
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        
        # 创建流式输出器
        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        # 生成参数
        generation_kwargs = {
            **model_inputs,
            "max_new_tokens": 512,
            "do_sample": True,
            "top_p": 0.8,
            "top_k": 50,
            "temperature": 0.7,
            "repetition_penalty": 1.1,
            "use_cache": True,
            "streamer": streamer,
            "pad_token_id": tokenizer.eos_token_id
        }
        
        # 在单独线程中生成
        thread = threading.Thread(target=lambda: model.generate(**generation_kwargs))
        thread.start()
        
        # 流式输出
        print("🤖 Assistant: ", end="", flush=True)
        full_response = ""
        
        for new_text in streamer:
            print(new_text, end="", flush=True)
            full_response += new_text
        
        print()  # 换行
        thread.join()
        
        return full_response
        
    except ImportError:
        print("❌ 需要更新transformers版本以支持流式输出")
        print("请运行: pip install transformers>=4.21.0")
        return None

def main():
    """主函数 - 交互式流式对话"""
    print("=" * 60)
    print("🚀 Qwen2.5-1.5B 流式输出演示")
    print("=" * 60)
    
    # 加载模型
    model, tokenizer = setup_model()
    
    # 预设问题演示
    demo_questions = [
        "请简单介绍一下人工智能的发展历程。",
        "什么是大语言模型？它有哪些应用场景？", 
        "请解释一下什么是流式输出，它有什么优势？",
        "用一段话描述春天的美景。"
    ]
    
    print("\n📝 预设问题演示:")
    print("-" * 40)
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n[问题 {i}] {question}")
        print("-" * 40)
        
        start_time = time.time()
        response = stream_chat(model, tokenizer, question)
        elapsed_time = time.time() - start_time
        
        print(f"\n⏱️ 生成耗时: {elapsed_time:.2f} 秒")
        print("=" * 60)
        
        # 暂停一下，便于观察
        time.sleep(1)
    
    # 交互式对话
    print("\n💬 交互式对话模式 (输入 'quit' 退出):")
    print("-" * 40)
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出', 'q']:
                print("👋 再见！")
                break
            
            if not user_input:
                continue
                
            print("-" * 40)
            start_time = time.time()
            response = stream_chat(model, tokenizer, user_input)
            elapsed_time = time.time() - start_time
            
            print(f"\n⏱️ 生成耗时: {elapsed_time:.2f} 秒")
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n\n👋 程序被中断，再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")

if __name__ == "__main__":
    main() 