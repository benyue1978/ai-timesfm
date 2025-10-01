import numpy as np
import matplotlib.pyplot as plt
import timesfm

# 设置中文字体 - 尝试多种字体以确保兼容性
import matplotlib.font_manager as fm
import os

def setup_chinese_font():
    """设置中文字体，确保中文显示正常"""
    # 直接指定字体文件路径
    font_paths = [
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    ]
    
    available_fonts = []
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                # 添加字体到 matplotlib
                fm.fontManager.addfont(font_path)
                available_fonts.append(font_path)
                print(f"成功加载字体: {font_path}")
            except Exception as e:
                print(f"加载字体失败 {font_path}: {e}")
    
    # 获取字体名称
    chinese_fonts = []
    for font in fm.fontManager.ttflist:
        font_name = font.name.lower()
        if any(keyword in font_name for keyword in ['wqy', 'noto', 'zenhei', 'microhei']):
            chinese_fonts.append(font.name)
    
    print(f"找到的中文字体: {chinese_fonts}")
    
    # 设置字体优先级
    if chinese_fonts:
        plt.rcParams['font.sans-serif'] = chinese_fonts + ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
        print(f"使用字体: {chinese_fonts[0]}")
    else:
        print("未找到中文字体，使用英文标签")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12

# 设置中文字体
setup_chinese_font()

# 配置常量
HORIZON = 256  # 预测点数

# 加载模型
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")

model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=256,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )
)

# 生成预测
point_forecast, quantile_forecast = model.forecast(
    horizon=HORIZON,
    inputs=[
        np.linspace(0, 1, 100),
        np.sin(np.linspace(0, 20, 67)),
    ],  # Two dummy inputs
)

print(f"Point forecast shape: {point_forecast.shape}")
print(f"Quantile forecast shape: {quantile_forecast.shape}")

# 创建可视化
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# 输入数据
input1 = np.linspace(0, 1, 100)
input2 = np.sin(np.linspace(0, 20, 67))

# 第一个时间序列
axes[0].plot(input1, label='输入数据1: 线性趋势', linewidth=2)
axes[0].plot(range(100, 100 + HORIZON), point_forecast[0], 'r-', label='点预测', linewidth=2)

# 添加分位数区间
quantiles = quantile_forecast[0]
for i in range(1, 9):  # 10th to 90th percentiles
    alpha = 0.1 if i in [1, 8] else 0.05
    axes[0].fill_between(range(100, 100 + HORIZON), quantiles[:, i], quantiles[:, i+1], 
                        alpha=alpha, color='red')

axes[0].set_title('时间序列1: 线性趋势预测', fontsize=14, fontweight='bold')
axes[0].set_xlabel('时间步长')
axes[0].set_ylabel('数值')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 第二个时间序列
axes[1].plot(input2, label='输入数据2: 正弦波', linewidth=2)
axes[1].plot(range(67, 67 + HORIZON), point_forecast[1], 'r-', label='点预测', linewidth=2)

# 添加分位数区间
quantiles2 = quantile_forecast[1]
for i in range(1, 9):  # 10th to 90th percentiles
    alpha = 0.1 if i in [1, 8] else 0.05
    axes[1].fill_between(range(67, 67 + HORIZON), quantiles2[:, i], quantiles2[:, i+1], 
                        alpha=alpha, color='red')

axes[1].set_title('时间序列2: 正弦波预测', fontsize=14, fontweight='bold')
axes[1].set_xlabel('时间步长')
axes[1].set_ylabel('数值')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/songy/timesfm/timesfm_forecast_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印预测统计信息
print("\n=== 预测统计信息 ===")
print(f"时间序列 1 预测值范围: [{point_forecast[0].min():.4f}, {point_forecast[0].max():.4f}]")
print(f"时间序列 2 预测值范围: [{point_forecast[1].min():.4f}, {point_forecast[1].max():.4f}]")

print("\n=== 分位数预测详情 ===")
print("时间序列 1 的 50% 分位数 (中位数):")
print(quantile_forecast[0, :, 5])  # 50th percentile
print("\n时间序列 2 的 50% 分位数 (中位数):")
print(quantile_forecast[1, :, 5])  # 50th percentile
