import torch
import sys

print("=== PyTorch GPU 支持测试 ===")
print(f"Python 版本: {sys.version}")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 版本: {torch.version.cuda if torch.cuda.is_available() else '不可用'}")
print(f"CUDA 可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    print(f"GPU 设备数量: {device_count}")
    
    for i in range(device_count):
        device_name = torch.cuda.get_device_name(i)
        device_properties = torch.cuda.get_device_properties(i)
        total_memory = device_properties.total_memory / 1024**2  # 转换为MB
        
        print(f"\nGPU {i}:")
        print(f"  名称: {device_name}")
        print(f"  计算能力: {device_properties.major}.{device_properties.minor}")
        print(f"  总内存: {total_memory:.2f} MB")
        print(f"  CUDA 核心数: {device_properties.multi_processor_count}")
    
    # 尝试分配一些内存并进行简单计算
    print("\n尝试进行GPU计算测试...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        result = torch.matmul(x, y)
        print("GPU计算测试成功!")
        print(f"计算结果形状: {result.shape}")
        print(f"GPU内存使用情况:")
        print(f"  已分配: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"  最大已分配: {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")
    except Exception as e:
        print(f"GPU计算测试失败: {e}")
else:
    print("\n未检测到可用GPU，检查以下可能原因:")
    print("1. PyTorch安装的是CPU版本，不是CUDA版本")
    print("2. NVIDIA驱动程序未正确安装或版本不兼容")
    print("3. CUDA工具包未正确安装")
    print("4. 显卡可能不是NVIDIA CUDA支持的型号")
    
    # 检查PyTorch安装路径，查看是否是CUDA版本
    print(f"\nPyTorch 安装路径: {torch.__file__}")
    
    # 提示如何安装CUDA版本
    print("\n推荐的解决方法:")
    print("1. 卸载当前PyTorch:")
    print("   pip uninstall torch torchvision torchaudio")
    print("2. 安装CUDA版本的PyTorch:")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("   或访问 https://pytorch.org/get-started/locally/ 获取适合您系统的安装命令")