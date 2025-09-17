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

# 单次推理
summary = summarize(prompt)
inference_time = time.time() - start_time

print(f"推理完成，耗时: {inference_time:.2f} 秒")
print("=" * 60)
print("推理结果:")
print(summary)
print("=" * 60)

# 显示 CPU 使用情况
print("CPU 使用情况监控:")
monitor_cpu()

summary2 = summarize(prompt2)
print("推理结果2:")
print(summary2)
