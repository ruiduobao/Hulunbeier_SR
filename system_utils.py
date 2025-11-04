import matplotlib
import matplotlib.pyplot as plt
import psutil
import torch
import multiprocessing as mp

# 更完善的中文字体配置函数
def setup_chinese_font():
    """
    配置matplotlib中文字体显示
    目的：解决matplotlib显示中文字符时出现方框或乱码的问题
    """
    import matplotlib.font_manager as fm
    
    # 获取系统中可用的字体列表
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 常见的中文字体列表（按优先级排序）
    chinese_fonts = [
        'SimHei',           # 黑体
        'Microsoft YaHei',  # 微软雅黑
        'SimSun',          # 宋体
        'KaiTi',           # 楷体
        'FangSong',        # 仿宋
        'Arial Unicode MS', # Arial Unicode MS
        'Noto Sans CJK SC', # Noto Sans中文
        'Source Han Sans'   # 思源黑体
    ]
    
    # 寻找可用的中文字体
    chosen_font = None
    for font in chinese_fonts:
        if font in available_fonts:
            chosen_font = font
            break
    
    if chosen_font:
        plt.rcParams['font.sans-serif'] = [chosen_font]
        print(f"已设置中文字体: {chosen_font}")
    else:
        # 如果没有找到中文字体，尝试使用默认配置
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        print("警告：未找到合适的中文字体，使用默认配置")
    
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def detect_system_capabilities():
    """
    检测系统性能并推荐处理设置
    目的：根据电脑配置自动选择最优的处理参数
    
    返回:
    dict: 包含系统性能信息和推荐设置的字典
    """
    # 获取系统信息
    cpu_count = mp.cpu_count()
    memory_gb = psutil.virtual_memory().total / (1024**3)
    
    # 检测是否有GPU
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        gpu_memory_gb = 0
    
    print(f"💻 系统配置检测:")
    print(f"  - CPU核心数: {cpu_count}")
    print(f"  - 系统内存: {memory_gb:.1f} GB")
    print(f"  - GPU可用: {'是' if gpu_available else '否'}")
    if gpu_available:
        print(f"  - GPU显存: {gpu_memory_gb:.1f} GB")
    
    # 根据配置推荐设置
    if cpu_count >= 8 and memory_gb >= 16:
        # 高性能电脑 - 使用多进程
        config = {
            'performance_level': 'high',
            'max_workers': 10,  # 用户指定10个进程
            'chunk_size': 1024 if memory_gb >= 32 else 512,
            'use_parallel': True,
            'use_processes': True,  # 新增：使用多进程
            'description': '高性能模式 - 使用10个进程并行处理'
        }
    elif cpu_count >= 4 and memory_gb >= 8:
        # 中等性能电脑 - 使用多进程但进程数较少
        config = {
            'performance_level': 'medium',
            'max_workers': 4,
            'chunk_size': 256,
            'use_parallel': True,
            'use_processes': True,
            'description': '平衡模式 - 使用4个进程并行处理'
        }
    else:
        # 低性能电脑 - 使用线程池
        config = {
            'performance_level': 'low',
            'max_workers': 2,
            'chunk_size': 128,
            'use_parallel': False,
            'use_processes': False,
            'description': '兼容模式 - 单线程处理以确保稳定性'
        }
    
    print(f"🚀 推荐处理模式: {config['description']}")
    if config['use_parallel']:
        if config.get('use_processes', False):
            print(f"  - 并行进程数: {config['max_workers']}")
            print(f"  - 处理方式: 多进程（CPU密集型优化）")
        else:
            print(f"  - 并行线程数: {config['max_workers']}")
            print(f"  - 处理方式: 多线程")
        print(f"  - 数据块大小: {config['chunk_size']}")
    
    return config 