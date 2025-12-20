"""
天气API调用模块 - OpenWeatherMap
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from core.config import WEATHER_API_KEY, WEATHER_API_URL, LUOYANG_CITY_LAT, LUOYANG_CITY_LON, LUOYANG_CITY_NAME


class WeatherAPI:
    """天气API调用类（OpenWeatherMap）"""
    
    def __init__(self, api_key=None):
        """初始化"""
        self.api_key = api_key or WEATHER_API_KEY
        self.base_url = WEATHER_API_URL
        self.default_lat = LUOYANG_CITY_LAT
        self.default_lon = LUOYANG_CITY_LON
    
    def get_realtime_weather(self, lat=None, lon=None, city_name=None):
        """获取实时天气数据
        
        Args:
            lat: 纬度（可选）
            lon: 经度（可选）
            city_name: 城市名称（可选）
        """
        lat = lat or self.default_lat
        lon = lon or self.default_lon
        
        print(f"正在获取坐标 ({lat}, {lon}) 的实时天气...")
        
        url = f"{self.base_url}/weather"
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric',  # 使用摄氏度
            'lang': 'zh_cn'  # 中文
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                
                # 解析OpenWeatherMap数据格式
                main = data.get('main', {})
                weather = data.get('weather', [{}])[0]
                wind = data.get('wind', {})
                
                print("实时天气数据获取成功")
                return {
                    'temperature': round(main.get('temp', 0), 1),
                    'feels_like': round(main.get('feels_like', 0), 1),
                    'humidity': main.get('humidity', 0),
                    'wind_speed': round(wind.get('speed', 0) * 3.6, 1),  # m/s 转 km/h
                    'wind_direction': self._get_wind_direction(wind.get('deg', 0)),
                    'weather_condition': weather.get('description', ''),
                    'pressure': main.get('pressure', 0),
                    'visibility': round(data.get('visibility', 0) / 1000, 1),  # 米转公里
                    'update_time': datetime.fromtimestamp(data.get('dt', 0)).strftime('%Y-%m-%d %H:%M:%S')
                }
            elif response.status_code == 401:
                print("错误: API密钥无效，请检查WEATHER_API_KEY配置")
            else:
                print(f"API请求失败: {response.status_code}")
        except Exception as e:
            print(f"获取实时天气失败: {e}")
        
        return None
    
    def _get_wind_direction(self, deg):
        """将角度转换为风向"""
        directions = ['北风', '东北风', '东风', '东南风', '南风', '西南风', '西风', '西北风']
        index = round(deg / 45) % 8
        return directions[index]
    
    def get_forecast_7d(self, lat=None, lon=None):
        """获取7天天气预报
        
        注意：OpenWeatherMap免费计划只提供5天预报，
        8天需要One Call API 3.0（需要付费）
        """
        lat = lat or self.default_lat
        lon = lon or self.default_lon
        
        print(f"正在获取坐标 ({lat}, {lon}) 的天气预报...")
        
        url = f"{self.base_url}/forecast"
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric',
            'lang': 'zh_cn',
            'cnt': 40  # 5天每3小时数据
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                forecast_list = data.get('list', [])
                
                # 按天聚合数据
                daily_data = {}
                for item in forecast_list:
                    date = datetime.fromtimestamp(item['dt']).date()
                    date_str = date.strftime('%Y-%m-%d')
                    
                    if date_str not in daily_data:
                        daily_data[date_str] = {
                            'temps': [],
                            'humidity': [],
                            'weather': [],
                            'wind_speed': [],
                            'precipitation': 0
                        }
                    
                    daily_data[date_str]['temps'].append(item['main']['temp'])
                    daily_data[date_str]['humidity'].append(item['main']['humidity'])
                    daily_data[date_str]['weather'].append(item['weather'][0]['description'])
                    daily_data[date_str]['wind_speed'].append(item['wind']['speed'])
                    
                    # 累计降水量
                    if 'rain' in item:
                        daily_data[date_str]['precipitation'] += item['rain'].get('3h', 0)
                
                # 转换为每日汇总
                result = []
                for date_str, values in sorted(daily_data.items()):
                    result.append({
                        'date': date_str,
                        'temp_max': round(max(values['temps']), 1),
                        'temp_min': round(min(values['temps']), 1),
                        'humidity': round(sum(values['humidity']) / len(values['humidity']), 1),
                        'weather_day': values['weather'][0] if values['weather'] else '',
                        'weather_night': values['weather'][-1] if len(values['weather']) > 1 else values['weather'][0],
                        'wind_dir': '',  # OpenWeatherMap需要额外处理
                        'wind_speed': round(sum(values['wind_speed']) / len(values['wind_speed']) * 3.6, 1),
                        'precipitation': round(values['precipitation'], 1)
                    })
                
                print(f"成功获取 {len(result)} 天的预报数据")
                return pd.DataFrame(result)
            elif response.status_code == 401:
                print("错误: API密钥无效")
        except Exception as e:
            print(f"获取天气预报失败: {e}")
        
        return pd.DataFrame()
    
    def search_city(self, city_name):
        """搜索城市获取经纬度"""
        print(f"正在搜索城市: {city_name}")
        
        # 如果API密钥为空，返回模拟数据
        if not self.api_key:
            print("⚠️ API密钥未配置，返回模拟城市数据")
            return self._get_mock_cities(city_name)
        
        # OpenWeatherMap的Geocoding API
        url = "http://api.openweathermap.org/geo/1.0/direct"
        params = {
            'q': city_name,
            'limit': 5,
            'appid': self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            print(f"API响应状态码: {response.status_code}")
            
            if response.status_code == 200:
                cities = response.json()
                if cities:
                    result = []
                    for city in cities:
                        result.append({
                            'name': city.get('name', ''),
                            'local_name': city.get('local_names', {}).get('zh', city.get('name', '')),
                            'lat': city.get('lat', 0),
                            'lon': city.get('lon', 0),
                            'country': city.get('country', ''),
                            'state': city.get('state', '')
                        })
                    print(f"找到 {len(result)} 个匹配的城市")
                    return result
                else:
                    print(f"⚠️ API未返回结果，尝试使用模拟数据")
                    return self._get_mock_cities(city_name)
            elif response.status_code == 401:
                print(f"⚠️ API密钥无效或未激活: {self.api_key[:10]}...")
                print("请检查API密钥是否正确，或等待API密钥激活（可能需要2小时）")
                return self._get_mock_cities(city_name)
            else:
                print(f"⚠️ API请求失败: {response.status_code}, {response.text}")
                return self._get_mock_cities(city_name)
        except Exception as e:
            print(f"搜索城市失败: {e}")
            return self._get_mock_cities(city_name)
    
    def _get_mock_cities(self, city_name):
        """返回模拟城市数据（常用中国城市）"""
        print(f"返回 {city_name} 的模拟数据")
        
        # 中国主要城市坐标
        cities_db = {
            '北京': {'lat': 39.9042, 'lon': 116.4074, 'name': 'Beijing'},
            '上海': {'lat': 31.2304, 'lon': 121.4737, 'name': 'Shanghai'},
            '广州': {'lat': 23.1291, 'lon': 113.2644, 'name': 'Guangzhou'},
            '深圳': {'lat': 22.5431, 'lon': 114.0579, 'name': 'Shenzhen'},
            '成都': {'lat': 30.5728, 'lon': 104.0668, 'name': 'Chengdu'},
            '杭州': {'lat': 30.2741, 'lon': 120.1551, 'name': 'Hangzhou'},
            '西安': {'lat': 34.3416, 'lon': 108.9398, 'name': "Xi'an"},
            '武汉': {'lat': 30.5928, 'lon': 114.3055, 'name': 'Wuhan'},
            '济南': {'lat': 36.6512, 'lon': 117.1208, 'name': 'Jinan'},
            '青岛': {'lat': 36.0671, 'lon': 120.3826, 'name': 'Qingdao'},
            '南京': {'lat': 32.0603, 'lon': 118.7969, 'name': 'Nanjing'},
            '重庆': {'lat': 29.4316, 'lon': 106.9123, 'name': 'Chongqing'},
            '天津': {'lat': 39.3434, 'lon': 117.3616, 'name': 'Tianjin'},
            '长沙': {'lat': 28.2282, 'lon': 112.9388, 'name': 'Changsha'},
            '郑州': {'lat': 34.7466, 'lon': 113.6253, 'name': 'Zhengzhou'},
            '洛阳': {'lat': 34.6197, 'lon': 112.4540, 'name': 'Luoyang'},
        }
        
        # 查找匹配的城市
        result = []
        for city_cn, info in cities_db.items():
            if city_name.lower() in city_cn.lower() or city_name.lower() in info['name'].lower():
                result.append({
                    'name': info['name'],
                    'local_name': city_cn,
                    'lat': info['lat'],
                    'lon': info['lon'],
                    'country': 'CN',
                    'state': ''
                })
        
        if not result:
            # 如果没找到，返回洛阳作为默认
            result.append({
                'name': 'Luoyang',
                'local_name': '洛阳',
                'lat': 34.6197,
                'lon': 112.4540,
                'country': 'CN',
                'state': ''
            })
            print(f"未找到 '{city_name}'，返回默认城市：洛阳")
        
        return result
    
    def get_historical_weather_mock(self, city='洛阳', days=365):
        """生成模拟历史天气数据（用于训练模型）"""
        print(f"正在生成 {city} 过去 {days} 天的模拟历史数据...")
        
        import numpy as np
        
        # 基础温度参数
        base_temp = 15
        seasonal_amplitude = 15
        
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        # 生成带季节性的温度数据
        day_of_year = np.array([d.timetuple().tm_yday for d in dates])
        seasonal = seasonal_amplitude * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        noise = np.random.normal(0, 3, days)
        temperature = base_temp + seasonal + noise
        
        # 生成其他相关数据
        humidity = 50 + 30 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10, days)
        humidity = np.clip(humidity, 20, 90)
        
        wind_speed = np.abs(np.random.normal(10, 5, days))
        pressure = 1013 + np.random.normal(0, 10, days)
        precipitation = np.maximum(0, np.random.exponential(2, days))
        
        df = pd.DataFrame({
            'city': city,
            'date': dates,
            'temperature': temperature.round(1),
            'humidity': humidity.round(1),
            'wind_speed': wind_speed.round(1),
            'wind_direction': np.random.choice(['北', '东北', '东', '东南', '南', '西南', '西', '西北'], days),
            'weather_condition': np.random.choice(['晴', '多云', '阴', '小雨', '中雨'], days, p=[0.4, 0.3, 0.15, 0.1, 0.05]),
            'pressure': pressure.round(1),
            'precipitation': precipitation.round(1)
        })
        
        print(f"成功生成 {len(df)} 条历史数据")
        return df


# 全局天气API实例
weather_api = WeatherAPI()
