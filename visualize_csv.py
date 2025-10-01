import numpy as np
import pandas as pd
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

# 加载CSV数据
print("正在加载CSV数据...")
train_data = pd.read_csv('/home/songy/timesfm/train.csv')
test_data = pd.read_csv('/home/songy/timesfm/test.csv')

print(f"训练数据形状: {train_data.shape}")
print(f"测试数据形状: {test_data.shape}")

# 选择几个不同的时间序列进行预测
# 按store和product分组，选择前几个序列
unique_combinations = train_data.groupby(['store', 'product']).size().reset_index(name='count')
print(f"唯一的时间序列组合数: {len(unique_combinations)}")

# 选择前3个时间序列进行预测
selected_series = []
for i in range(min(3, len(unique_combinations))):
    store = unique_combinations.iloc[i]['store']
    product = unique_combinations.iloc[i]['product']
    
    # 获取该组合的时间序列数据
    series_data = train_data[
        (train_data['store'] == store) & 
        (train_data['product'] == product)
    ].sort_values('Date')
    
    # 提取数值列
    values = series_data['number_sold'].values
    selected_series.append({
        'store': store,
        'product': product,
        'values': values,
        'dates': series_data['Date'].values
    })
    
    print(f"序列 {i+1}: Store {store}, Product {product}, 长度: {len(values)}")

# 准备输入数据
input_series = [series['values'] for series in selected_series]

print(f"\n准备预测 {len(input_series)} 个时间序列...")

# 加载模型
print("正在加载TimesFM模型...")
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
print("正在生成预测...")
point_forecast, quantile_forecast = model.forecast(
    horizon=HORIZON,
    inputs=input_series,
)

print(f"点预测形状: {point_forecast.shape}")
print(f"分位数预测形状: {quantile_forecast.shape}")

# 创建可视化
fig, axes = plt.subplots(len(selected_series), 1, figsize=(15, 5 * len(selected_series)))

if len(selected_series) == 1:
    axes = [axes]

for i, (series, ax) in enumerate(zip(selected_series, axes)):
    # 绘制历史数据
    ax.plot(series['values'], label=f'历史数据 (Store {series["store"]}, Product {series["product"]})', 
            linewidth=2, color='blue')
    
    # 绘制预测数据
    start_idx = len(series['values'])
    end_idx = start_idx + HORIZON
    ax.plot(range(start_idx, end_idx), point_forecast[i], 'r-', 
            label='点预测', linewidth=2)
    
    # 添加分位数区间
    quantiles = quantile_forecast[i]
    for j in range(1, 9):  # 10th to 90th percentiles
        alpha = 0.1 if j in [1, 8] else 0.05
        ax.fill_between(range(start_idx, end_idx), quantiles[:, j], quantiles[:, j+1], 
                        alpha=alpha, color='red')
    
    ax.set_title(f'时间序列 {i+1}: Store {series["store"]}, Product {series["product"]} 销售预测', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('时间步长')
    ax.set_ylabel('销售数量')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加垂直分割线
    ax.axvline(x=start_idx, color='green', linestyle='--', alpha=0.7, 
               label='预测起点')

plt.tight_layout()
plt.savefig('/home/songy/timesfm/csv_forecast_visualization.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印预测统计信息
print("\n=== 预测统计信息 ===")
for i, series in enumerate(selected_series):
    print(f"\n时间序列 {i+1} (Store {series['store']}, Product {series['product']}):")
    print(f"  历史数据范围: [{series['values'].min():.0f}, {series['values'].max():.0f}]")
    print(f"  预测值范围: [{point_forecast[i].min():.0f}, {point_forecast[i].max():.0f}]")
    print(f"  预测均值: {point_forecast[i].mean():.2f}")
    print(f"  预测标准差: {point_forecast[i].std():.2f}")

print("\n=== 分位数预测详情 ===")
for i, series in enumerate(selected_series):
    print(f"\n时间序列 {i+1} 的 50% 分位数 (中位数):")
    print(quantile_forecast[i, :, 5])  # 50th percentile



