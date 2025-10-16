import os
# 添加环境变量设置，尝试忽略CUDA计算能力检查
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0 9.0+PTX"  # 添加向后兼容性
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"  # 优化显存分配

import torch
# 尝试启用TF32加速（适用于较新的GPU）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# 禁用一些可能导致兼容性问题的检查
torch.backends.cudnn.benchmark = False  # 禁用自动调优，避免兼容性问题

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import time
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 模型和分词器变量
model = None
tokenizer = None
model_loaded = False
loading_error = None

# 配置模型路径和参数
# 使用基础7B模型，这是在Hugging Face上存在的模型版本
MODEL_NAME = "deepseek-ai/deepseek-llm-7b-base"
# 注意：用户需要自己决定是否使用量化，这里默认使用4位量化以节省内存
USE_4BIT_QUANTIZATION = True

# 加载模型的函数
def load_model():
    global model, tokenizer, model_loaded, loading_error
    try:
        logger.info("开始加载模型 %s", MODEL_NAME)
        
        # 详细检查GPU状态
        logger.info("详细检查GPU状态...")
        logger.info(f"PyTorch版本: {torch.__version__}")
        logger.info(f"CUDA是否可用: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            current_device = torch.cuda.current_device()
            device_name = torch.cuda.get_device_name(current_device)
            logger.info(f"检测到{gpu_count}个可用GPU")
            logger.info(f"当前GPU: {current_device} - {device_name}")
            # 尝试获取GPU内存信息
            try:
                gpu_mem_total = torch.cuda.get_device_properties(current_device).total_memory / 1024**2
                gpu_mem_allocated = torch.cuda.memory_allocated(current_device) / 1024**2
                logger.info(f"GPU内存总量: {gpu_mem_total:.2f} MB")
                logger.info(f"已分配GPU内存: {gpu_mem_allocated:.2f} MB")
            except:
                logger.info("无法获取GPU内存信息")
                
            # 对于RTX 5060 Laptop GPU，使用4位量化以适应8GB显存
            logger.info("为RTX 5060 Laptop GPU配置4位量化，以适应8GB显存限制")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            # 直接映射到GPU 0，绕过可能的兼容性问题
            device_map = {"": 0}
        else:
            logger.warning("未检测到可用GPU，这可能是因为:")
            logger.warning("1. PyTorch未安装CUDA支持版本")
            logger.warning("2. NVIDIA驱动程序版本不兼容")
            logger.warning("3. CUDA工具包未正确安装")
            quantization_config = None
            device_map = "auto"
        
        # 加载分词器
        logger.info("加载分词器...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        
        # 加载模型
        logger.info("加载模型...这可能需要一些时间，请耐心等待...")
        logger.info(f"使用设备映射: {device_map}")
        logger.info(f"使用量化: {quantization_config is not None}")
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            device_map=device_map,
            quantization_config=quantization_config,
            dtype=torch.float16,  # 使用半精度以节省显存
            low_cpu_mem_usage=True,  # 优化CPU内存使用
            # 禁用自动卸载，强制使用GPU
            offload_folder=None,
            offload_state_dict=False,
            # 添加兼容性选项
            use_safetensors=True,
            # 明确禁用Flash Attention和优化，使用基本实现确保兼容性
            attn_implementation="eager"  # 强制使用最基础的注意力实现，避免兼容性问题
        )
        
        # 检查模型实际所在设备
        if hasattr(model, 'device'):
            logger.info(f"模型加载到设备: {model.device}")
        else:
            # 检查模型的第一个参数所在设备
            try:
                first_param = next(model.parameters())
                logger.info(f"模型参数位于设备: {first_param.device}")
            except:
                logger.info("无法确定模型所在设备")
        
        model_loaded = True
        logger.info("模型加载成功！")
    except Exception as e:
        logger.error("模型加载失败: %s", str(e))
        loading_error = str(e)

# API端点：检查模型状态
@app.route('/status', methods=['GET'])
def get_status():
    return jsonify({
        "model_loaded": model_loaded,
        "loading_error": loading_error,
        "model_name": MODEL_NAME
    })

# API端点：生成回复
@app.route('/generate', methods=['POST'])
def generate_response():
    if not model_loaded:
        return jsonify({"error": "模型尚未加载完成"}), 503
    
    try:
        data = request.json
        if not data or "prompt" not in data:
            return jsonify({"error": "请求中缺少prompt参数"}), 400
        
        prompt = data["prompt"]
        max_length = data.get("max_length", 1024)
        temperature = data.get("temperature", 0.7)
        top_p = data.get("top_p", 0.9)
        
        # 由于使用的是基础模型，不使用聊天模板，直接编码输入文本
        # 生成input_ids和attention_mask
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        input_ids = inputs.input_ids.to(model.device)
        attention_mask = inputs.attention_mask.to(model.device)
        
        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 提取生成的文本（去除输入部分）
        generated_text = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
        
        return jsonify({
            "response": generated_text,
            "prompt": prompt
        })
    except Exception as e:
        logger.error("生成回复时出错: %s", str(e))
        return jsonify({"error": str(e)}), 500

# 启动时在后台加载模型
def start_model_loading():
    threading.Thread(target=load_model).start()

if __name__ == '__main__':
    # 开始在后台加载模型
    start_model_loading()
    
    # 启动Flask服务器
    port = int(os.environ.get('PORT', 5000))
    logger.info("启动Flask服务器在端口 %d...", port)
    logger.info("模型正在后台加载，请先调用 /status 检查模型加载状态")
    app.run(host='0.0.0.0', port=port, debug=False)