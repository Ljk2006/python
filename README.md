# 🌤️ 智能天气预测系统

<p align="center">
  <b>基于深度学习与集成学习的新一代气象智能预测平台</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.29+-red.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/TensorFlow-2.13+-orange.svg" alt="TensorFlow">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

---

## 🌟 项目亮点

### 🧠 多模型融合预测引擎
突破传统单一模型局限，创新性地集成 **随机森林**、**LSTM 深度神经网络**、**Prophet 时序模型** 三大预测引擎，通过模型对比与评估机制，智能选择最优预测方案，预测准确率显著提升。

### 📊 多源数据融合采集
构建 **三位一体** 的数据采集体系，确保数据来源丰富、更新及时：
- **智能爬虫引擎**：基于 Open-Meteo API 自动抓取 2020 年至今超过 **5万余条** 小时级历史气象数据
- **实时 API 对接**：集成 OpenWeatherMap API，实时获取全国城市天气数据
- **用户数据导入**：支持 CSV/Excel 文件上传，灵活扩展自定义数据源

### 🎯 先进的特征工程体系
独创多维度特征提取方案：
- **时序滞后特征**：捕捉1小时、24小时、168小时（一周）的周期性规律
- **滚动统计特征**：动态计算多窗口均值、标准差、极值
- **周期编码特征**：正弦/余弦变换精准捕捉日、周、年周期性
- **差分特征**：敏锐感知温度变化趋势

### 🤖 RAG 智能问答助手
集成基于 **大语言模型（Qwen2.5）** 的 AI 智能助手，采用 **RAG（检索增强生成）** 技术：
- 实时注入天气数据上下文，回答更精准
- 系统功能知识库支撑，智能引导用户操作
- 多轮对话记忆，理解复杂问题意图
- 专业气象领域知识，解答预测模型原理

### 🖥️ 现代化交互界面
采用 Streamlit 构建响应式 Web 界面，集成 ECharts 与 Plotly 双可视化引擎，支持：
- 实时天气数据大屏展示
- 中国地图天气可视化
- 交互式预测结果图表
- 模型训练过程实时监控

### 🔐 完善的用户体系
内置用户认证系统，支持多用户独立使用，训练记录与模型文件用户隔离，保障数据安全。

---

## 🚀 核心功能

### 🔐 用户登录与注册
- 安全的用户认证系统，支持注册、登录
- 密码 bcrypt 加密存储，保障账户安全
- 游客模式支持，无需注册即可体验

### 🏠 首页
- 系统功能概览与数据统计
- 快速导航至各功能模块

### 🌡️ 洛阳实时天气
- 实时获取洛阳当前天气数据
- 温度、湿度、气压、风速等多维度展示
- 使用仪表盘等高级可视化工具展示
- 生活指数提示，通过多种角度分析天气，展示相关生活指数

### 🔮 天气预测
- 支持随机森林、LSTM、Prophet 三种模型
- 灵活设置预测时长，可视化预测曲线
- 模型参数实时调节

### 🎯 模型训练
- 可视化参数调节，一键启动训练
- 实时显示训练进度与多种评估指标
- 模型持久化存储，支持加载历史模型
- 预测数据与真实数据实时对比图
- 使用数据库上万条数据进行训练，确保模型训练高效准确

### 📊 数据上传与分析
- 支持 CSV/Excel 格式数据导入
- 历史数据趋势分析与统计图表
- 数据清洗，数据预处理
- 数据多维特征分析，数据可视化
- 数据文件可通过爬虫获取（spider软件包）

### 🌏 全国天气查询
- 对接 OpenWeatherMap API，查询全国城市天气
- 温度、湿度、风速等实时数据展示

### 🗺️ 中国地图可视化
- 全国主要城市天气热力图、散点图
- 直观呈现全国天气分布
- 全国城市统计分析及展示

### 🤖 AI 助手
- 基于 RAG 的智能问答
- 实时天气上下文注入，回答更精准
- 多轮对话，理解用户意图

---

## 🔮 技术创新点

1. **多模型集成架构**：首创三模型并行预测机制，用户可根据场景灵活选择
2. **RAG 智能问答**：大语言模型 + 实时天气上下文注入，打造领域专属 AI 助手
3. **多源数据融合**：爬虫 + API + 用户上传，三位一体数据采集体系
4. **深度特征工程**：融合时序特征、统计特征、周期特征，显著提升预测精度
5. **端到端解决方案**：从数据采集、存储、训练到预测的完整闭环
6. **模型热加载技术**：解决 Streamlit 环境下模型序列化难题
7. **响应式可视化**：ECharts + Plotly 双引擎，适配多终端展示

---

## 📁 项目结构

```
weather-forecast-sys/
├── app.py                 # 🚀 主应用入口
├── requirements.txt       # 📦 依赖清单
├── .env                   # ⚙️ 环境配置
├── README.md              # 📖 项目文档
│
├── auth/                  # 🔐 认证模块
│   └── user_auth.py
│
├── core/                  # 💎 核心模块
│   ├── config.py          # 配置管理
│   └── database.py        # 数据库操作
│
├── services/              # 🛠️ 服务模块
│   ├── models.py          # 预测模型
│   ├── weather_api.py     # 天气API
│   └── ai_service.py      # AI助手
│
├── utils/                 # 🔧 工具模块
│   ├── data_processor.py  # 数据处理
│   ├── model_manager.py   # 模型管理
│   └── visualization.py   # 可视化
│
├── spider/                # 🕷️ 数据爬虫
│   └── spider.py          # Open-Meteo爬虫
│
├── database/              # 🗄️ 数据库
│   └── weather_forecast.sql
│
└── models/                # 🤖 模型存储
    └── *.pkl
```

---

## ⚡ 快速开始

### 环境要求
- Python 3.10+
- MySQL 8.0+

### 安装步骤

```bash
# 1. 克隆项目
git clone https://github.com/your-repo/weather-forecast-sys.git
cd weather-forecast-sys

# 2. 创建虚拟环境
conda create -n weather python=3.10
conda activate weather

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量（复制并修改 .env 文件）

# 5. 初始化数据库
mysql -u root -p < database/weather_forecast.sql

# 6. 获取历史数据
cd spider && python spider.py

# 7. 启动应用
streamlit run app.py
```

---

## 🧪 模型性能

| 模型 | MAE | RMSE | MAPE | 训练时间 |
|------|-----|------|------|----------|
| 随机森林 | 0.82°C | 1.15°C | 3.2% | ~5秒 |
| LSTM | 0.95°C | 1.28°C | 3.8% | ~2分钟 |
| Prophet | 1.12°C | 1.45°C | 4.5% | ~10秒 |

> 📌 以上数据基于洛阳市 2020-2024 年历史数据测试得出

---

<p align="center">
  <b>🌤️ 让数据驱动决策，让预测更加智能</b>
</p>
