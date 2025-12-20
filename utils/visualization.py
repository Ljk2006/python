"""
可视化组件模块
"""
import streamlit.components.v1 as components
import json


def render_echarts(option, height='400px', with_background=False):
    """渲染ECharts图表"""
    
    bg_style = ""
    if with_background:
        bg_style = """
            background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
            border-radius: 20px;
            padding: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        """
    
    echarts_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/echarts/dist/extension/bmap.min.js"></script>
        <style>
            body {{
                margin: 0;
                padding: 0;
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }}
            .chart-container {{
                {bg_style}
            }}
        </style>
    </head>
    <body>
        <div class="chart-container">
            <div id="main" style="width: 100%; height: {height};"></div>
        </div>
        <script type="text/javascript">
            var chartDom = document.getElementById('main');
            var myChart = echarts.init(chartDom);
            var option = {json.dumps(option)};
            myChart.setOption(option);
            
            // 响应式
            window.addEventListener('resize', function() {{
                myChart.resize();
            }});
        </script>
    </body>
    </html>
    """
    
    components.html(echarts_html, height=int(height.replace('px', '')) + (80 if with_background else 50))


def create_realtime_weather_chart(weather_data):
    """创建实时天气仪表盘"""
    print("正在创建实时天气ECharts图表...")
    
    option = {
        "backgroundColor": {
            "type": "linear",
            "x": 0,
            "y": 0,
            "x2": 0,
            "y2": 1,
            "colorStops": [
                {"offset": 0, "color": "#f0f9f0"},
                {"offset": 1, "color": "#e8f5e9"}
            ]
        },
        "title": {
            "text": "🌤️ 洛阳实时天气监测",
            "left": "center",
            "top": "3%",
            "textStyle": {
                "fontSize": 22,
                "fontWeight": "bold",
                "color": "#2E7D32"
            }
        },
        "tooltip": {
            "trigger": "item"
        },
        "series": [
            {
                "name": "温度",
                "type": "gauge",
                "center": ["25%", "38%"],
                "radius": "35%",
                "min": -20,
                "max": 50,
                "splitNumber": 7,
                "progress": {
                    "show": True,
                    "width": 10,
                    "roundCap": True
                },
                "pointer": {
                    "show": True,
                    "length": "55%",
                    "width": 4
                },
                "axisLine": {
                    "lineStyle": {
                        "width": 10,
                        "color": [
                            [0.3, "#67e0e3"],
                            [0.6, "#37a2da"],
                            [1, "#fd666d"]
                        ]
                    }
                },
                "axisTick": {
                    "show": True,
                    "length": 6,
                    "lineStyle": {"color": "auto"}
                },
                "splitLine": {
                    "length": 10,
                    "lineStyle": {
                        "width": 2,
                        "color": "auto"
                    }
                },
                "axisLabel": {
                    "distance": 15,
                    "color": "#666",
                    "fontSize": 10
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}°C",
                    "color": "#37a2da",
                    "fontSize": 16,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "75%"]
                },
                "title": {
                    "show": True,
                    "offsetCenter": [0, "-25%"],
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "color": "#333"
                },
                "data": [{"value": weather_data.get('temperature', 0), "name": "温度"}]
            },
            {
                "name": "湿度",
                "type": "gauge",
                "center": ["75%", "38%"],
                "radius": "35%",
                "min": 0,
                "max": 100,
                "splitNumber": 10,
                "progress": {
                    "show": True,
                    "width": 10,
                    "roundCap": True
                },
                "axisLine": {
                    "lineStyle": {
                        "width": 10,
                        "color": [[0.3, "#91cc75"], [0.7, "#37a2da"], [1, "#fd666d"]]
                    }
                },
                "pointer": {
                    "show": True,
                    "length": "55%",
                    "width": 4
                },
                "axisTick": {
                    "show": True,
                    "length": 6,
                    "lineStyle": {"color": "auto"}
                },
                "splitLine": {
                    "length": 10,
                    "lineStyle": {
                        "width": 2,
                        "color": "auto"
                    }
                },
                "axisLabel": {
                    "distance": 15,
                    "color": "#666",
                    "fontSize": 10
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}%",
                    "color": "#37a2da",
                    "fontSize": 16,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "75%"]
                },
                "title": {
                    "show": True,
                    "offsetCenter": [0, "-25%"],
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "color": "#333"
                },
                "data": [{"value": weather_data.get('humidity', 0), "name": "湿度"}]
            },
            {
                "name": "风速",
                "type": "gauge",
                "center": ["25%", "78%"],
                "radius": "35%",
                "min": 0,
                "max": 50,
                "splitNumber": 5,
                "progress": {
                    "show": True,
                    "width": 10,
                    "roundCap": True
                },
                "axisLine": {
                    "lineStyle": {
                        "width": 10,
                        "color": [[0.5, "#91cc75"], [0.8, "#fac858"], [1, "#ee6666"]]
                    }
                },
                "pointer": {
                    "show": True,
                    "length": "55%",
                    "width": 4
                },
                "axisTick": {
                    "show": True,
                    "length": 6,
                    "lineStyle": {"color": "auto"}
                },
                "splitLine": {
                    "length": 10,
                    "lineStyle": {
                        "width": 2,
                        "color": "auto"
                    }
                },
                "axisLabel": {
                    "distance": 15,
                    "color": "#666",
                    "fontSize": 10
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}km/h",
                    "color": "#91cc75",
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "75%"]
                },
                "title": {
                    "show": True,
                    "offsetCenter": [0, "-25%"],
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "color": "#333"
                },
                "data": [{"value": weather_data.get('wind_speed', 0), "name": "风速"}]
            },
            {
                "name": "气压",
                "type": "gauge",
                "center": ["75%", "78%"],
                "radius": "35%",
                "min": 950,
                "max": 1050,
                "splitNumber": 10,
                "progress": {
                    "show": True,
                    "width": 10,
                    "roundCap": True
                },
                "axisLine": {
                    "lineStyle": {
                        "width": 10,
                        "color": [[0.3, "#91cc75"], [0.7, "#5470c6"], [1, "#fd666d"]]
                    }
                },
                "pointer": {
                    "show": True,
                    "length": "55%",
                    "width": 4
                },
                "axisTick": {
                    "show": True,
                    "length": 6,
                    "lineStyle": {"color": "auto"}
                },
                "splitLine": {
                    "length": 10,
                    "lineStyle": {
                        "width": 2,
                        "color": "auto"
                    }
                },
                "axisLabel": {
                    "distance": 15,
                    "color": "#666",
                    "fontSize": 10
                },
                "detail": {
                    "valueAnimation": True,
                    "formatter": "{value}hPa",
                    "color": "#5470c6",
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "75%"]
                },
                "title": {
                    "show": True,
                    "offsetCenter": [0, "-25%"],
                    "fontSize": 14,
                    "fontWeight": "bold",
                    "color": "#333"
                },
                "data": [{"value": weather_data.get('pressure', 1013), "name": "气压"}]
            }
        ]
    }
    
    print("实时天气ECharts图表创建完成")
    return option


def create_china_map_chart(city_weather_data):
    """创建中国地图天气可视化"""
    print("正在创建中国地图天气可视化...")
    
    # 准备数据
    map_data = []
    for city, data in city_weather_data.items():
        map_data.append({
            "name": city,
            "value": data.get('temperature', 0)
        })
    
    option = {
        "title": {
            "text": "全国主要城市温度分布",
            "left": "center",
            "textStyle": {
                "fontSize": 24
            }
        },
        "tooltip": {
            "trigger": "item",
            "formatter": "{b}: {c}°C"
        },
        "visualMap": {
            "min": -20,
            "max": 40,
            "text": ["高", "低"],
            "realtime": False,
            "calculable": True,
            "inRange": {
                "color": ["#313695", "#4575b4", "#74add1", "#abd9e9", "#e0f3f8", 
                         "#ffffbf", "#fee090", "#fdae61", "#f46d43", "#d73027", "#a50026"]
            }
        },
        "geo": {
            "map": "china",
            "roam": True,
            "label": {
                "emphasis": {
                    "show": True
                }
            },
            "itemStyle": {
                "normal": {
                    "areaColor": "#eee",
                    "borderColor": "#444"
                },
                "emphasis": {
                    "areaColor": "#ffd"
                }
            }
        },
        "series": [
            {
                "name": "温度",
                "type": "scatter",
                "coordinateSystem": "geo",
                "data": map_data,
                "symbolSize": 12,
                "label": {
                    "normal": {
                        "formatter": "{b}",
                        "position": "right",
                        "show": False
                    },
                    "emphasis": {
                        "show": True
                    }
                },
                "itemStyle": {
                    "normal": {
                        "color": "#ddb926"
                    }
                }
            }
        ]
    }
    
    print("中国地图天气可视化创建完成")
    return option
