"""
配置文件
"""
import os
from dotenv import load_dotenv

# 加载环境变量 (本地开发用)
load_dotenv()

def get_config(key, default=''):
    """获取配置，优先从 Streamlit secrets 读取，否则从环境变量读取"""
    try:
        import streamlit as st
        if hasattr(st, 'secrets') and key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key, default)

# 数据库配置
DB_CONFIG = {
    'host': get_config('DB_HOST', 'localhost'),
    'port': int(get_config('DB_PORT', 3306)),
    'user': get_config('DB_USER', ''),
    'password': get_config('DB_PASSWORD', ''),
    'database': get_config('DB_NAME', ''),
    'charset': 'utf8mb4'
}

# 天气API配置 - 同样使用 get_config 确保线上可用
WEATHER_API_KEY = get_config('WEATHER_API_KEY', '')
WEATHER_API_URL = get_config('WEATHER_API_URL', 'https://api.openweathermap.org/data/2.5')

# AI助手配置 (如果有用到硅基流动)
SILICON_API_KEY = get_config('SILICON_API_KEY', '')

# 洛阳城市坐标
LUOYANG_CITY_LAT = 34.6197
LUOYANG_CITY_LON = 112.4540
LUOYANG_CITY_NAME = 'Luoyang'

MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 200,
        'look_back': 24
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