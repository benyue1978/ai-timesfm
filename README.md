# TimesFM 时间序列预测可视化项目

这是一个使用 Google 的 TimesFM-2.5 google/timesfm-2.5-200m-pytorch 模型进行时间序列预测和可视化的项目。项目使用真实的时间序列销售数据进行预测，并生成中文可视化图表。

## 📊 数据集

本项目使用的数据集来自 Kaggle：
- **数据集名称**: Time Series Practice Dataset
- **来源**: [https://www.kaggle.com/datasets/samuelcortinhas/time-series-practice-dataset](https://www.kaggle.com/datasets/samuelcortinhas/time-series-practice-dataset)
- **数据描述**: 包含多个商店和产品的销售时间序列数据
- **训练数据**: `train.csv` (230,090 条记录)
- **测试数据**: `test.csv` (25,550 条记录)

### 数据格式
```csv
Date,store,product,number_sold
2010-01-01,0,0,801
2010-01-02,0,0,810
...
```

## 🚀 功能特性

- **多时间序列预测**: 支持同时预测多个时间序列
- **不确定性量化**: 提供分位数预测区间 (10th-90th 百分位)
- **中文可视化**: 完整的中文标签和图表
- **灵活配置**: 可调整预测长度和模型参数
- **真实数据**: 使用实际销售数据进行预测

## 📋 环境要求

- Python 3.8+
- PyTorch
- TimesFM
- Matplotlib
- Pandas
- NumPy

## 🛠️ 安装

1. 克隆项目：
```bash
git clone <repository-url>
cd timesfm
```

2. 创建虚拟环境：
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate  # Windows
```

3. 安装依赖：
```bash
pip install -r requirements.txt
```

4. 安装中文字体（Linux/WSL）：
```bash
sudo apt update
sudo apt install -y fonts-wqy-zenhei fonts-wqy-microhei fonts-noto-cjk
```

## 📖 使用方法

### 基础示例（虚拟数据）
```bash
python visualize_example.py
```

### CSV 数据预测
```bash
python visualize_csv.py
```

## 🔧 配置

在脚本中可以调整以下参数：

```python
# 预测长度
HORIZON = 256  # 预测点数

# 模型配置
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
```

## 📁 项目结构

```
timesfm/
├── README.md                           # 项目说明
├── requirements.txt                    # 依赖列表
├── .gitignore                         # Git 忽略文件
├── example.py                         # 基础示例脚本
├── visualize_example.py               # 虚拟数据可视化
├── visualize_csv.py                   # CSV 数据可视化
├── train.csv                          # 训练数据
├── test.csv                           # 测试数据
├── timesfm_forecast_visualization.png # 虚拟数据预测图
└── csv_forecast_visualization.png     # CSV 数据预测图
```

## 📈 输出说明

### 预测结果
- **点预测**: 最可能的预测值
- **分位数预测**: 10th-90th 百分位的不确定性区间
- **统计信息**: 预测值的范围、均值、标准差

### 可视化图表
- **历史数据**: 蓝色线条显示原始时间序列
- **预测数据**: 红色线条显示点预测
- **不确定性区间**: 红色半透明区域显示预测不确定性
- **预测起点**: 绿色虚线标记预测开始位置

## 🎯 示例结果

项目会生成以下预测结果：

```
=== 预测统计信息 ===

时间序列 1 (Store 0, Product 0):
  历史数据范围: [747, 921]
  预测值范围: [791, 893]
  预测均值: 855.92
  预测标准差: 32.19

时间序列 2 (Store 0, Product 1):
  历史数据范围: [641, 884]
  预测值范围: [643, 713]
  预测均值: 665.86
  预测标准差: 22.69
```

## 🔍 技术细节

### TimesFM 模型
- **模型**: TimesFM 2.5 200M PyTorch
- **预训练**: Google 预训练模型
- **特点**: 支持多变量时间序列预测
- **不确定性**: 内置分位数预测功能

### 数据处理
- 自动选择多个时间序列进行预测
- 支持不同长度的时间序列
- 自动处理缺失值和异常值

### 可视化
- 中文字体自动检测和加载
- 高分辨率图表输出 (300 DPI)
- 响应式图表布局

## 🤝 贡献

欢迎提交 Issue 和 Pull Request 来改进这个项目。

## 📄 许可证

本项目遵循 MIT 许可证。

## 🙏 致谢

- [TimesFM](https://github.com/google-research/timesfm) - Google 时间序列预测模型
- [Kaggle 数据集](https://www.kaggle.com/datasets/samuelcortinhas/time-series-practice-dataset) - 提供训练数据
- [Matplotlib](https://matplotlib.org/) - 可视化库
- [Pandas](https://pandas.pydata.org/) - 数据处理库
