#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-1.5B 模型封装模块
基于参考程序 localtest.py 实现的生产级模型封装
提供流式和阻塞式推理接口，支持 WebSocket 集成
"""

import os
import time
import logging
import threading
from typing import Generator, Optional, Dict, Any
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 导入流式输出相关
try:
    from transformers import TextStreamer, TextIteratorStreamer
    STREAMING_AVAILABLE = True
except ImportError:
    STREAMING_AVAILABLE = False

logger = logging.getLogger(__name__)


class Qwen25Model:
    """
    Qwen2.5-1.5B 模型封装类
    
    提供生产级的模型加载、推理和资源管理功能
    支持流式和阻塞式推理，针对 CPU 进行优化
    """
    
    def __init__(self, 
                 model_path: str = "/home/jbj/openai/modle/txtModle/Qwen2.5-1.5B-Instruct",
                 temperature: float = 0.7,
                 max_new_tokens: int = 256,
                 top_p: float = 0.8,
                 top_k: int = 50,
                 repetition_penalty: float = 1.1,
                 device: str = "auto",
                 cpu_threads: Optional[int] = None):
        """
        初始化 Qwen2.5-1.5B 模型
        
        Args:
            model_path: 模型路径，默认为本地模型路径
            temperature: 控制生成随机性的温度参数
            max_new_tokens: 最大生成令牌数
            top_p: 核采样参数
            top_k: Top-K 采样参数
            repetition_penalty: 重复惩罚参数
            device: 设备类型，"auto" 自动选择
            cpu_threads: CPU 线程数，None 为自动检测
        """
        self.model_path = model_path
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.device = device
        
        # 模型和分词器
        self.model = None
        self.tokenizer = None
        
        # 线程安全锁
        self._lock = threading.RLock()
        self._is_loaded = False
        
        # 设置 CPU 优化
        self._setup_cpu_optimization(cpu_threads)
        
        # 初始化模型
        self._load_model()
        
        logger.info(f"Qwen25Model 初始化完成，模型路径: {model_path}")
    
    def _setup_cpu_optimization(self, cpu_threads: Optional[int] = None):
        """设置 CPU 优化配置"""
        if cpu_threads is None:
            cpu_threads = max(1, os.cpu_count() - 2)  # 保留2个核心给系统
        
        logger.info(f"配置 CPU 优化: {cpu_threads} 线程")
        
        # 设置环境变量
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_threads)
        os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_threads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_threads)
        
        # 设置 PyTorch 并行线程
        torch.set_num_threads(cpu_threads)
        torch.set_num_interop_threads(cpu_threads)
    
    def _load_model(self):
        """加载模型和分词器"""
        try:
            logger.info("开始加载 Qwen2.5-1.5B 模型...")
            
            # 检查模型路径
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"模型路径不存在: {self.model_path}")
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                use_fast=True,
                trust_remote_code=True
            )
            
            # 加载模型 - CPU 优化配置
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,      # CPU 上使用 float32 更快
                device_map="auto",               # 自动设备映射
                low_cpu_mem_usage=True,         # 减少 CPU 内存使用
                use_cache=True,                 # 启用 KV 缓存
                trust_remote_code=True
            )
            
            # 设置为评估模式
            self.model.eval()
            
            # 尝试启用 JIT 优化
            try:
                self.model = torch.jit.optimize_for_inference(self.model)
                logger.info("✅ 已启用 JIT 优化")
            except Exception as e:
                logger.warning(f"⚠️ JIT 优化不可用: {e}")
            
            self._is_loaded = True
            logger.info("✅ 模型加载完成")
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            raise RuntimeError(f"模型加载失败: {e}")
    
    def _prepare_input(self, 提示: str) -> Dict[str, torch.Tensor]:
        """准备模型输入"""
        messages = [{"role": "user", "content": 提示}]
        text = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        return self.tokenizer([text], return_tensors="pt").to(self.model.device)
    
    def _get_generation_config(self) -> Dict[str, Any]:
        """获取生成配置"""
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": True,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "repetition_penalty": self.repetition_penalty,
            "use_cache": True,
            "pad_token_id": self.tokenizer.eos_token_id
        }
    
    def generate_blocking(self, prompts: str) -> str:
        """
        返回完整生成结果的阻塞式推理
        
        Args:
            prompts: 用于摘要处理的输入文本
            
        Returns:
            str: 生成的完整摘要文本
        """
        if not self._is_loaded:
            raise RuntimeError("模型未正确加载")
        
        with self._lock:
            try:
                # 准备输入
                model_inputs = self._prepare_input(prompts)
                generation_config = self._get_generation_config()
                
                # 生成
                with torch.no_grad():
                    outputs = self.model.generate(**model_inputs, **generation_config)
                
                # 解码结果
                gen_ids = outputs[0][len(model_inputs.input_ids[0]):]
                result = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                
                logger.debug(f"生成摘要完成，长度: {len(result)} 字符")
                return result
                
            except Exception as e:
                logger.error(f"生成摘要失败: {e}")
                raise RuntimeError(f"生成摘要失败: {e}")
            
    def generate_stream(self, prompts: str) -> Generator[str, None, None]:
        """
        使用生成器进行流式推理以处理结果
        每次生成的输出都应返回完整的累积文本（而非单个的标记）
        
        Args:
            提示: 用于摘要的输入文本
            
        Yields:
            str: 每一步生成的累积文本内容
        """
        if not self._is_loaded:
            raise RuntimeError("模型未正确加载")
        
        if not STREAMING_AVAILABLE:
            # 如果不支持流式输出，回退到普通方式
            logger.warning("流式输出不可用，回退到阻塞式推理")
            yield self.generate_blocking(prompts)
            return
        
        with self._lock:
            try:
                # 准备输入
                model_inputs = self._prepare_input(prompts)
                generation_config = self._get_generation_config()
                
                # 创建流式输出器
                streamer = TextIteratorStreamer(
                    self.tokenizer,
                    skip_prompt=True,           # 跳过输入prompt
                    skip_special_tokens=True,   # 跳过特殊token
                    clean_up_tokenization_spaces=True
                )
                
                # 添加流式输出器到生成配置
                generation_config["streamer"] = streamer
                
                # 在单独线程中运行生成，避免阻塞
                def generate_in_thread():
                    with torch.no_grad():
                        self.model.generate(**model_inputs, **generation_config)
                
                thread = threading.Thread(target=generate_in_thread)
                thread.start()
                
                # 流式输出累积文本
                partial_text = ""
                for new_text in streamer:
                    partial_text += new_text
                    yield new_text
                
                thread.join()  # 等待生成完成
                
                logger.debug(f"流式生成完成，最终长度: {len(partial_text)} 字符")
                
            except Exception as e:
                logger.error(f"流式生成失败: {e}")
                raise RuntimeError(f"流式生成失败: {e}")
    
    def is_loaded(self) -> bool:
        """检查模型是否已加载"""
        return self._is_loaded
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "model_path": self.model_path,
            "is_loaded": self._is_loaded,
            "streaming_available": STREAMING_AVAILABLE,
            "device": str(self.model.device) if self.model else None,
            "config": {
                "temperature": self.temperature,
                "max_new_tokens": self.max_new_tokens,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty
            }
        }
    
    def close(self):
        """清理资源"""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            self._is_loaded = False
            
            # 清理 GPU 缓存（如果使用）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            logger.info("模型资源已清理")
    
    def __del__(self):
        """析构函数，确保资源清理"""
        try:
            self.close()
        except Exception:
            pass  # 忽略析构时的错误


# # 便利函数
# def create_qwen25_model(**kwargs) -> Qwen25Model:
#     """
#     创建 Qwen25Model 实例的便利函数
    
#     Args:
#         **kwargs: 传递给 Qwen25Model 构造函数的参数
        
#     Returns:
#         Qwen25Model: 初始化完成的模型实例
#     """
#     return Qwen25Model(**kwargs)


if __name__ == "__main__":
    # 简单测试
    logging.basicConfig(level=logging.INFO)
    
    try:
        ##单例初始化
        model = Qwen25Model()
        test_prompt = """
对以下会议记录进行总结：
国足的这场耻辱性的大败已经成为了这两天中国体育界最大的话题。我们来看一下前国脚樊志毅对此的点评，一项直性子的范大将军直言道，国足这样输球，
直怕是连面子都不要了。你说职能部门，职能部门一一届、一届、一届花了多少个足球协会主席了？改过不了，换汤不换药啊，人家卡马球也有理由说的，
我带的是什么队啊？我带的西班牙队啊，你一批批的是什么人啊，你叫我带中国足球，现在什么水平？就这么几个人，你赵鹏什么都在踢，足会他能踢吗？
踢不了，就这个能力知道吗？这下下去我要输液来了，你泰国队输完输越来在送缅甸，现在没人输了。另一方面来说，中国队是备战二零一八世界杯。
最早我觉得你我已经说了，你像这样的比赛本身就没有打好基础，你能跟我保证在一七年或者一六年这样关键的比赛他能能赢啊，务实一点，我确认什么？
我把自己战术打法足球的这个理念先搞懂，小高带的蛮好的，你把他去换了干什么？你告诉我在合肥输个一比五，你都要告诉我怎么解释呢？他脸脸都不要了。
请根据以下模板，填写会议纪要内容：
会议主题：【请填写会议主题】
会议时间：【请填写会议日期，例如：2025年9月18日】
会议结论：【请用一句话概括本次会议最重要的决定或结论】
行动项：
@[负责人姓名]：【请详细描述任务内容】，截止日期：【请填写截止日期，例如：2025年9月22日】
@[负责人姓名]：【请详细描述任务内容】，截止日期：【请填写截止日期，例如：2025年9月25日】
(可根据需要添加更多行动项)
"""
        
        ##使用方法1 测试阻塞式推理
        print("=== 阻塞式推理测试 ===")
        result = model.generate_blocking(test_prompt)
        print(f"结果: {result}")
        
        # ##测试流式推理
        # print("\n=== 流式推理测试 ===")
        # ##=== 流式推理测试 ===
        # # 当前长度: 64
        # # for partial in model.generate_stream_length(test_prompt):
        # #     print(f"当前长度: {len(partial)}", end="\r")
        # # print(f"\n最终结果: {partial}")

        ##使用方法2
        # print("\n=== 流式推理测试 ===")
        # accumulated=""
        # for partial in model.generate_stream(test_prompt):
        #     accumulated += partial
        #     print(partial) 
        # print(f"\n最终结果: {accumulated}")
    except Exception as e:
        print(f"测试失败: {e}")
    finally:
        if 'model' in locals():
            model.close()
