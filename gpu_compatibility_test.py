import os
import torch
import time

# 设置环境变量以尝试解决兼容性问题
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0 9.0+PTX"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

print("=== RTX 5060 Laptop GPU LLM兼容性测试 ===")
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA版本: {torch.version.cuda}")

# 检查GPU可用性
if not torch.cuda.is_available():
    print("错误: 未检测到CUDA可用的GPU")
    exit(1)

# 获取GPU信息
device = torch.device("cuda:0")
print(f"\n使用设备: {device}")
print(f"GPU名称: {torch.cuda.get_device_name(device)}")

# 尝试创建一个小型模型并在GPU上运行
try:
    print("\n测试1: 创建小型模型并移至GPU...")
    
    # 创建一个非常小的线性层模型作为测试
    small_model = torch.nn.Linear(1000, 1000)
    
    # 直接将模型移至GPU
    start_time = time.time()
    small_model = small_model.to(device)
    move_time = time.time() - start_time
    print(f"模型移至GPU耗时: {move_time:.4f}秒")
    
    # 检查模型是否在GPU上
    first_param = next(small_model.parameters())
    print(f"模型参数所在设备: {first_param.device}")
    
    # 测试前向计算
    print("\n测试2: 执行模型前向计算...")
    input_tensor = torch.randn(100, 1000).to(device)
    
    # 预热
    for _ in range(3):
        _ = small_model(input_tensor)
    
    # 测量性能
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            output = small_model(input_tensor)
    compute_time = time.time() - start_time
    
    print(f"100次前向计算耗时: {compute_time:.4f}秒")
    print(f"每次计算平均耗时: {compute_time/100:.6f}秒")
    print(f"计算结果形状: {output.shape}")
    
    # 检查GPU内存使用情况
    print("\nGPU内存使用情况:")
    print(f"  已分配: {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB")
    print(f"  最大已分配: {torch.cuda.max_memory_allocated(device) / 1024**2:.2f} MB")
    
    print("\n结论: 基本的GPU计算功能正常工作!")
    
    # 提供解决方案建议
    print("\n=== 针对RTX 5060 Laptop GPU的解决方案 ===")
    print("1. 问题分析:")
    print("   - 您的GPU计算能力(sm_120)比当前PyTorch支持的最高版本(sm_90)更新")
    print("   - 虽然有警告，但基本GPU功能仍然可用")
    print("\n2. 推荐解决方案:")
    print("   a. 安装最新的PyTorch nightly版本，它可能增加了对sm_120的支持:")
    print("      pip uninstall torch torchvision torchaudio")
    print("      pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu118")
    print("   ")
    print("   b. 或者，我们可以修改模型加载代码，绕过兼容性检查:")
    print("      - 使用device_map={\"\": 0}强制使用GPU")
    print("      - 使用8位或4位量化减小模型大小")
    print("      - 使用low_cpu_mem_usage=True优化内存使用")
    print("   ")
    print("3. 针对您的8GB显存限制:")
    print("   - 使用量化技术(4位或8位)将模型大小减少75-80%")
    print("   - 对于7B参数模型，4位量化后约需3.5-4GB显存")
    print("   - 这样即使有兼容性警告，也能在您的GPU上正常运行")
    
except Exception as e:
    print(f"测试失败: {e}")
    print("\n=== 故障排除建议 ===")
    print("1. 尝试更新NVIDIA驱动到最新版本")
    print("2. 安装PyTorch nightly版本以获取最新的GPU支持")
    print("3. 考虑使用量化技术减小模型大小")
    print("4. 检查您的显卡是否有其他应用占用显存")