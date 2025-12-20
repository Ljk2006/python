"""
配置文件
"""
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 数据库配置
DB_CONFIG = {
    'host': os.getenv('DB_HOST', ''),
    'port': int(os.getenv('DB_PORT', )),
    'user': os.getenv('DB_USER', ''),
    'password': os.getenv('DB_PASSWORD', ''),
    'database': os.getenv('DB_NAME', ''),
    'charset': 'utf8mb4'
}

# 天气API配置（OpenWeatherMap）
WEATHER_API_KEY = os.getenv('WEATHER_API_KEY', '')
WEATHER_API_URL = os.getenv('WEATHER_API_URL', 'https://api.openweathermap.org/data/2.5')

# 洛阳城市坐标（OpenWeatherMap使用经纬度）
LUOYANG_CITY_LAT = 34.6197  # 洛阳纬度
LUOYANG_CITY_LON = 112.4540  # 洛阳经度
LUOYANG_CITY_NAME = 'Luoyang'  # 洛阳城市名称

MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 200,  # 树的数量
        'look_back': 24  # 回朐24小时
    },
    'prophet': {
        'yearly_seasonality': True,
        'weekly_seasonality': True,
        'daily_seasonality': False
    },
    'lstm': {
        'units': 64,
        'epochs': 100,
        'batch_size': 32,
        'look_back': 24
    }
}
