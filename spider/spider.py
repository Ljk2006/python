import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
from datetime import datetime, timedelta


def fetch_weather_data(start_date=None, end_date=None, save_csv=False):
    """
    从 Open-Meteo API 获取洛阳天气数据
    
    Args:
        start_date: 开始日期
        end_date: 结束日期，默认为今天
        save_csv: 是否保存为CSV文件
    
    Returns:
        DataFrame: 天气数据
    """
    print(">>> 正在初始化天气数据爬虫...")
    
    # 配置缓存和重试
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    
    # 动态设定时间
    if end_date is None:
        end_date_str = datetime.now().strftime('%Y-%m-%d')
    else:
        end_date_str = end_date
    
    if start_date is None:
        # 默认获取最近7天的数据
        start_date_str = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
    else:
        start_date_str = start_date
    
    print(f">>> 目标城市: 洛阳 (34.68°N, 112.45°E)")
    print(f">>> 时间范围: {start_date_str} 至 {end_date_str}")
    
    # 请求参数
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 34.6836,
        "longitude": 112.4536,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "hourly": [
            "temperature_2m",      # 温度
            "precipitation",       # 总降水
            "rain",               # 降雨
            "snowfall",           # 降雪
            "wind_speed_10m",     # 风速
            "relative_humidity_2m", # 湿度
            "pressure_msl",       # 气压
            "wind_direction_10m", # 风向
            "cloud_cover"         # 云量
        ],
        "timezone": "Asia/Shanghai"
    }
    
    print(">>> 正在从 Open-Meteo 下载数据...")
    
    try:
        responses = openmeteo.weather_api(url, params=params)
        response = responses[0]
        
        # 处理数据
        hourly = response.Hourly()
        
        hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
        hourly_precipitation = hourly.Variables(1).ValuesAsNumpy()
        hourly_rain = hourly.Variables(2).ValuesAsNumpy()
        hourly_snowfall = hourly.Variables(3).ValuesAsNumpy()
        hourly_wind_speed_10m = hourly.Variables(4).ValuesAsNumpy()
        hourly_humidity = hourly.Variables(5).ValuesAsNumpy()
        hourly_pressure_msl = hourly.Variables(6).ValuesAsNumpy()
        hourly_wind_direction = hourly.Variables(7).ValuesAsNumpy()
        hourly_cloud_cover = hourly.Variables(8).ValuesAsNumpy()
        
        # 生成时间轴
        date_range = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
        
        # 格式化时间 (北京时间)
        date_range_beijing = date_range.tz_convert("Asia/Shanghai").tz_localize(None)
        
        # 组合 DataFrame
        df = pd.DataFrame({
            "北京时间": date_range_beijing,
            "温度(°C)": hourly_temperature_2m,
            "气压(hPa)": hourly_pressure_msl,
            "相对湿度(%)": hourly_humidity,
            "总降水量(mm)": hourly_precipitation,
            "降雨量(mm)": hourly_rain,
            "降雪量(cm)": hourly_snowfall,
            "风速(km/h)": hourly_wind_speed_10m,
            "风向(°)": hourly_wind_direction,
            "云量(%)": hourly_cloud_cover
        })
        
        print(f">>> 下载成功！共获取 {len(df)} 行小时级数据。")
        
        # 可选保存CSV
        if save_csv:
            csv_filename = "luoyang_weather_full_to_today.csv"
            df.to_csv(csv_filename, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d %H:%M:%S')
            print(f">>> 文件已保存为: {csv_filename}")
        
        return df
        
    except Exception as e:
        print(f">>> 爬取失败: {e}")
        return None


def fetch_recent_weather(days=7):
    """
    获取最近N天的天气数据（常用于项目启动时更新）
    
    Args:
        days: 获取最近多少天的数据
    
    Returns:
        DataFrame: 天气数据
    """
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    return fetch_weather_data(start_date=start_date, end_date=end_date)


# 如果直接运行此文件，执行完整爬取
if __name__ == "__main__":
    print(">>> 程序启动，正在初始化...")
    
    # 获取从2020年到今天的全部数据
    df = fetch_weather_data(
        start_date="2020-01-01",
        end_date=datetime.now().strftime('%Y-%m-%d'),
        save_csv=True
    )
    
    if df is not None:
        print(df.head(3))
        print(f"\n✅ 时间范围覆盖: {df['北京时间'].iloc[0]} 到 {df['北京时间'].iloc[-1]}")