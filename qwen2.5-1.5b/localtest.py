import os

# 获取实际 CPU 核心数并设置环境变量
cpu_count = os.cpu_count() - 2 # 保留2个核心给系统
print(f"检测到 CPU 核心数: {cpu_count}")

# 在导入 torch 前设置环境变量，确保所有计算库使用多线程
os.environ["OMP_NUM_THREADS"] = str(cpu_count)       # 控制 OpenMP 线程数
os.environ["MKL_NUM_THREADS"] = str(cpu_count)       # 控制 MKL 线程数
os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_count)  # 控制 OpenBLAS 线程数
os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_count)
os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_count)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from concurrent.futures import ThreadPoolExecutor

# 导入流式输出相关
try:
    from transformers import TextStreamer, TextIteratorStreamer
    streaming_available = True
    print("✅ 流式输出功能可用")
except ImportError:
    streaming_available = False
    print("⚠️ 流式输出功能不可用，请升级transformers版本")

# 设置 PyTorch 并行线程
torch.set_num_threads(cpu_count)                     # 控制 intra-op 并行，单个操作内多线程
torch.set_num_interop_threads(cpu_count)             # 控制 inter-op 并行，不同操作间多线程

print(f"配置多核心并行: {cpu_count} 线程")

# 模型名称或本地路径
model_name = "/home/jbj/openai/modle/txtModle/Qwen2.5-1.5B-Instruct"

# 加载模型与分词器 - 优化配置
print("正在加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,          # CPU 上使用 float32 更快
    device_map="auto",                   # 自动设备映射
    low_cpu_mem_usage=True,             # 减少 CPU 内存使用
    use_cache=True                      # 启用 KV 缓存
)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
model.eval()

# 启用推理优化
try:
    model = torch.jit.optimize_for_inference(model)
    print("✅ 已启用 JIT 优化")
except:
    print("⚠️ JIT 优化不可用")

print("模型加载完成")

# 定义推理函数
def summarize(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        # 使用采样而不是束搜索，在 CPU 上性能更好
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=256,
            do_sample=True,              # 使用采样
            top_p=0.8,                  # 核采样
            top_k=50,                   # Top-K 采样
            temperature=0.7,            # 控制随机性
            repetition_penalty=1.1,
            use_cache=True              # 启用 KV 缓存
        )
    gen_ids = outputs[0][len(model_inputs.input_ids[0]):]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)

# 流式输出推理函数
def summarize_stream(prompt: str):
    """
    流式生成函数，逐个token输出结果
    返回一个生成器，可以实时获取生成的内容
    """
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 获取输入长度，用于后续截取生成的部分
    input_length = model_inputs.input_ids.shape[1]
    
    with torch.no_grad():
        # 流式生成配置
        streamer_config = {
            "max_new_tokens": 256,
            "do_sample": True,
            "top_p": 0.8,
            "top_k": 50, 
            "temperature": 0.7,
            "repetition_penalty": 1.1,
            "use_cache": True,
            "pad_token_id": tokenizer.eos_token_id  # 避免警告
        }
        
        # 使用生成器进行流式输出
        for output in model.generate(**model_inputs, **streamer_config, return_dict_in_generate=True, output_scores=True):
            # 解码新生成的token
            generated_ids = output[input_length:]
            if len(generated_ids) > 0:
                # 只解码最新的token
                new_text = tokenizer.decode(generated_ids[-1:], skip_special_tokens=True)
                yield new_text

# def summarize_stream_simple(prompt: str):
#     """
#     简化版流式生成，逐步累积输出完整文本
#     """
#     messages = [{"role": "user", "content": prompt}]
#     text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
#     input_length = model_inputs.input_ids.shape[1]
#     generated_text = ""
    
#     with torch.no_grad():
#         # 手动控制生成过程
#         current_inputs = model_inputs.input_ids
#         past_key_values = None
        
#         for _ in range(256):  # 最大生成256个token
#             # 前向推理
#             outputs = model(
#                 input_ids=current_inputs,
#                 past_key_values=past_key_values,
#                 use_cache=True
#             )
            
#             # 获取下一个token的概率分布
#             next_token_logits = outputs.logits[0, -1, :]
            
#             # 应用采样策略
#             # Top-k 过滤
#             top_k_logits, top_k_indices = torch.topk(next_token_logits, 50)
#             # Top-p (nucleus) 采样
#             sorted_logits, sorted_indices = torch.sort(top_k_logits, descending=True)
#             cumulative_probs = torch.cumsum(torch.softmax(sorted_logits / 0.7, dim=-1), dim=-1)
#             sorted_indices_to_remove = cumulative_probs > 0.8
#             sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
#             sorted_indices_to_remove[..., 0] = 0
            
#             # 应用过滤
#             indices_to_remove = sorted_indices[sorted_indices_to_remove]
#             top_k_logits[torch.isin(top_k_indices, indices_to_remove)] = float('-inf')
            
#             # 采样下一个token
#             probs = torch.softmax(top_k_logits / 0.7, dim=-1)
#             next_token = torch.multinomial(probs, num_samples=1)
#             next_token_id = top_k_indices[next_token]
            
#             # 检查是否为结束token
#             if next_token_id.item() == tokenizer.eos_token_id:
#                 break
                
#             # 解码新token
#             new_text = tokenizer.decode([next_token_id.item()], skip_special_tokens=True)
#             generated_text += new_text
            
#             # 更新输入（只需要新token）
#             current_inputs = next_token_id.unsqueeze(0)
#             past_key_values = outputs.past_key_values
            
#             # 流式输出
#             yield generated_text

# 使用transformers内置流式输出（推荐方式）
def summarize_stream_optimized(prompt: str):
    """
    使用transformers内置TextIteratorStreamer的优化流式输出
    这是最推荐的流式输出方式
    """
    if not streaming_available:
        # 如果不支持流式输出，回退到普通方式
        yield summarize(prompt)
        return
    
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 创建流式输出器
    streamer = TextIteratorStreamer(
        tokenizer, 
        skip_prompt=True,           # 跳过输入prompt
        skip_special_tokens=True,   # 跳过特殊token
        clean_up_tokenization_spaces=True
    )
    
    # 生成配置
    generation_kwargs = {
        **model_inputs,
        "max_new_tokens": 256,
        "do_sample": True,
        "top_p": 0.8,
        "top_k": 50,
        "temperature": 0.7,
        "repetition_penalty": 1.1,
        "use_cache": True,
        "streamer": streamer,
        "pad_token_id": tokenizer.eos_token_id
    }
    
    # 在单独线程中运行生成，避免阻塞
    import threading
    thread = threading.Thread(target=lambda: model.generate(**generation_kwargs))
    thread.start()
    
    # 流式输出
    partial_text = ""
    for new_text in streamer:
        partial_text += new_text
        yield partial_text
    
    thread.join()  # 等待生成完成

# 简单的流式输出函数（打印到控制台）
def summarize_with_console_stream(prompt: str) -> str:
    """
    带控制台实时输出的推理函数
    """
    if not streaming_available:
        return summarize(prompt)
    
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 创建控制台流式输出器
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    with torch.no_grad():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=256,
            do_sample=True,
            top_p=0.8,
            top_k=50,
            temperature=0.7,
            repetition_penalty=1.1,
            use_cache=True,
            streamer=streamer,  # 自动打印到控制台
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 返回完整结果
    gen_ids = outputs[0][len(model_inputs.input_ids[0]):]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)

# 构建推理输入
prompt = """
请你总结以下文本内容，该文本是 FunASR WebSocket 增强实时语音转录的会议记录。请按照以下要求进行总结：
内容重点： 提炼会议讨论的关键议题、决策和结论。
详细程度： 在保证简洁的前提下，保留必要的细节信息，例如关键数据、人名、项目名称等。
格式： 使用关键点列表的形式呈现总结结果，每个关键点应清晰、完整。
信息突出： 适当地突出显示重要的时间节点、决策结果以及责任人。
请基于以上要求，对以下会议记录进行总结：
国足的这场耻辱性的大败已经成为了这两天中国体育界最大的话题。我们来看一下前国脚樊志毅对此的点评，一项直性子的范大将军直言道，国足这样输球，
直怕是连面子都不要了。你说职能部门，职能部门一一届、一届、一届花了多少个足球协会主席了？改过不了，换汤不换药啊，人家卡马球也有理由说的，
我带的是什么队啊？我带的西班牙队啊，你一批批的是什么人啊，你叫我带中国足球，现在什么水平？就这么几个人，你赵鹏什么都在踢，足会他能踢吗？
踢不了，就这个能力知道吗？这下下去我要输液来了，你泰国队输完输越来在送缅甸，现在没人输了。另一方面来说，中国队是备战二零一八世界杯。
最早我觉得你我已经说了，你像这样的比赛本身就没有打好基础，你能跟我保证在一七年或者一六年这样关键的比赛他能能赢啊，务实一点，我确认什么？
我把自己战术打法足球的这个理念先搞懂，小高带的蛮好的，你把他去换了干什么？你告诉我在合肥输个一比五，你都要告诉我怎么解释呢？他脸脸都不要了。
"""
prompt2 = """
中国体育界最大的话题是什么？
"""
# 性能监控函数
def monitor_cpu():
    """显示 CPU 使用情况"""
    try:
        import psutil
        cpu_percent = psutil.cpu_percent(interval=1, percpu=True)
        print(f"各核心 CPU 使用率: {[f'{x:.1f}%' for x in cpu_percent]}")
        print(f"平均 CPU 使用率: {sum(cpu_percent)/len(cpu_percent):.1f}%")
    except ImportError:
        print("请安装 psutil 来监控 CPU 使用情况: pip install psutil")

# 推理执行
print("开始推理...")
import time
start_time = time.time()

# # 单次推理
# summary =  result = summarize_with_console_stream(prompt)
# inference_time = time.time() - start_time

# print(f"推理完成，耗时: {inference_time:.2f} 秒")
# print("=" * 60)
# print("推理结果:")
# print(summary)
# print("=" * 60)

# # 显示 CPU 使用情况
# print("CPU 使用情况监控:")
# monitor_cpu()

# summary2 = summarize(prompt2)
# print("推理结果2:")
# print(summary2)

# ===== 流式输出演示 =====
print("\n" + "=" * 60)
print("流式输出演示:")
print("=" * 60)

def demo_streaming():
    test_prompt = """
你是一个专业的会议记录员，需要对提供的会议转录文本进行高度精炼且全面的总结。
**核心要求：**
1.  **内容全面：** 总结必须完全覆盖文本中的所有核心事件、观点、批评和事实依据。要点数量**不设上限，完全由文本的信息量决定**，确保无重要信息遗漏。
2.  **格式严格：** 输出必须严格遵循“**总体标题**”后接“**数字序号列表**”的格式。列表前不允许有任何其他文字。
3.  **语言风格：** 语言需极度简洁、专业，直接陈述事实与结论，并保留原文中的**关键人物姓名、具体引用和核心论据**。
**总结格式模板：**
**此处填写总体标题**
1.  [第一条要点，包含具体细节]
2.  [第二条要点，包含具体细节]
3.  [第三条要点，包含具体细节]
... (根据内容动态增加更多要点)
**请总结以下转录文本：**
国足的这场耻辱性的大败已经成为了这两天中国体育界最大的话题。我们来看一下前国脚樊志毅对此的点评，一项直性子的范大将军直言道，国足这样输球，
直怕是连面子都不要了。你说职能部门，职能部门一一届、一届、一届花了多少个足球协会主席了？改过不了，换汤不换药啊，人家卡马球也有理由说的，
我带的是什么队啊？我带的西班牙队啊，你一批批的是什么人啊，你叫我带中国足球，现在什么水平？就这么几个人，你赵鹏什么都在踢，足会他能踢吗？
踢不了，就这个能力知道吗？这下下去我要输液来了，你泰国队输完输越来在送缅甸，现在没人输了。另一方面来说，中国队是备战二零一八世界杯。
最早我觉得你我已经说了，你像这样的比赛本身就没有打好基础，你能跟我保证在一七年或者一六年这样关键的比赛他能能赢啊，务实一点，我确认什么？
我把自己战术打法足球的这个理念先搞懂，小高带的蛮好的，你把他去换了干什么？你告诉我在合肥输个一比五，你都要告诉我怎么解释呢？他脸脸都不要了。
"""
    #print(f"问题: {test_prompt}")
    
    # 方式1：使用优化的流式输出（推荐）
    # print("\n【方式1：优化流式输出】")
    # print("-" * 50)
    stream_start = time.time()
    
    # try:
    #     print("流式生成中... ")
    #     for partial_text in summarize_stream_optimized(test_prompt):
    #         # 实时更新显示
    #         print(f"\r当前长度: {len(partial_text)} 字符", end="", flush=True)
        
    #     stream_time = time.time() - stream_start
    #     print(f"\n✅ 优化流式推理完成，耗时: {stream_time:.2f} 秒")
    #     print("最终结果:")
    #     print(partial_text)
        
    # except Exception as e:
    #     print(f"\n❌ 优化流式输出错误: {e}")
    
    # 方式2：控制台流式输出
    # print("\n" + "=" * 50)
    # print("【方式2：控制台实时流式输出】")
    # print("-" * 50)
    # print("实时输出（边生成边显示）:")
    
    console_start = time.time()
    try:
        result = summarize_with_console_stream(test_prompt)
        console_time = time.time() - console_start
        print(f"\n✅ 控制台流式推理完成，耗时: {console_time:.2f} 秒")
    except Exception as e:
        print(f"\n❌ 控制台流式输出错误: {e}")
        result = summarize(test_prompt)
    
    # # 方式3：对比普通推理
    # print("\n" + "=" * 50)
    # print("【方式3：传统非流式输出对比】")
    # print("-" * 50)
    # normal_start = time.time()
    # normal_result = summarize(test_prompt)
    # normal_time = time.time() - normal_start
    # print(f"传统推理结果: {normal_result}")
    # print(f"✅ 传统推理完成，耗时: {normal_time:.2f} 秒")
    
    # # 性能对比
    # print("\n" + "=" * 50)
    # print("【性能对比总结】")
    # print("-" * 50)
    # if 'stream_time' in locals():
    #     print(f"优化流式输出耗时: {stream_time:.2f} 秒")
    # if 'console_time' in locals(): 
    #     print(f"控制台流式输出耗时: {console_time:.2f} 秒")
    # print(f"传统非流式耗时: {normal_time:.2f} 秒")
    # print("注意：流式输出的优势在于用户体验，而非总体性能")
    # print("用户可以立即看到输出开始，无需等待完整生成完成")

# 执行流式输出演示
demo_streaming()
