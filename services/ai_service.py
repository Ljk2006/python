"""
AI助手服务模块
"""
import os
import requests
import json
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

class AIAssistant:
    """AI助手类"""
    
    def __init__(self):
        self.api_key = os.getenv('SILICON_API_KEY', '')
        self.base_url = os.getenv('SILICON_BASE_URL', 'https://api.siliconflow.cn/v1')
        self.model_name = os.getenv('MODEL_NAME', 'Qwen/Qwen2.5-7B-Instruct')
        
        print(f"AI助手初始化:")
        print(f"- API密钥: {'已配置' if self.api_key else '未配置'}")
        print(f"- API地址: {self.base_url}")
        print(f"- 模型名称: {self.model_name}")
        
        if not self.api_key:
            print("警告: 未找到AI API密钥，AI助手功能将不可用")
    
    def test_connection(self):
        """测试API连接"""
        if not self.api_key:
            return False, "API密钥未配置"
        
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # 发送一个简单的测试请求
            data = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": "你好"}],
                "max_tokens": 10
            }
            
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=10
            )
            
            if response.status_code == 200:
                return True, "连接成功"
            else:
                return False, f"API错误: {response.status_code} - {response.text[:200]}"
                
        except Exception as e:
            return False, f"连接异常: {str(e)}"
    
    def get_system_prompt(self):
        """获取系统提示词，包含天气预测系统的上下文"""
        return """你是天气预测系统的AI助手，专门帮助用户解答关于天气预测、数据分析和系统使用的问题。

系统功能包括：
1. 洛阳实时天气查询和展示
2. 天气预测（支持随机森林、LSTM、Prophet模型）
3. 数据上传与分析（CSV文件处理）
4. 数据可视化（时间序列图、热力图、聚类分析等）
5. 全国天气查询
6. 中国地图可视化

请用简洁、专业的语言回答用户问题，重点关注：
- 天气数据分析方法
- 预测模型的选择和使用
- 数据处理和可视化技巧
- 系统功能使用指导

如果用户问题超出天气预测系统范围，请礼貌地引导回到相关话题。"""

    def chat(self, user_message, chat_history=None):
        """与AI进行对话"""
        print(f"AI助手收到消息: {user_message}")
        print(f"API密钥状态: {'已配置' if self.api_key else '未配置'}")
        print(f"API地址: {self.base_url}")
        print(f"模型名称: {self.model_name}")
        
        if not self.api_key:
            return "抱歉，AI服务暂时不可用，请检查API配置。"
        
        try:
            # 构建消息历史
            messages = [{"role": "system", "content": self.get_system_prompt()}]
            
            # 添加历史对话（最近5轮）
            if chat_history:
                for msg in chat_history[-10:]:  # 最多保留10条历史消息
                    if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                        messages.append({
                            "role": msg['role'],
                            "content": msg['content']
                        })
            
            # 添加当前用户消息
            messages.append({"role": "user", "content": user_message})
            
            print(f"发送消息数量: {len(messages)}")
            
            # 调用API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": self.model_name,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 1000,
                "stream": False
            }
            
            print("正在调用AI API...")
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            
            print(f"API响应状态码: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                ai_response = result['choices'][0]['message']['content']
                print(f"AI回复成功，长度: {len(ai_response)}")
                return ai_response
            else:
                error_text = response.text
                print(f"AI API错误: {response.status_code} - {error_text}")
                return f"抱歉，AI服务暂时不可用。错误代码: {response.status_code}\n详情: {error_text[:200]}"
                
        except requests.exceptions.Timeout:
            print("AI API请求超时")
            return "请求超时，请稍后重试。"
        except requests.exceptions.RequestException as e:
            print(f"AI API请求异常: {e}")
            return f"网络连接异常: {str(e)}"
        except Exception as e:
            print(f"AI服务异常: {e}")
            import traceback
            traceback.print_exc()
            return f"AI服务出现异常: {str(e)}"

    def get_weather_context(self, weather_data=None):
        """获取当前天气上下文，用于增强AI回答"""
        if weather_data:
            context = f"""
当前洛阳天气情况：
- 温度: {weather_data.get('temperature', 'N/A')}°C
- 湿度: {weather_data.get('humidity', 'N/A')}%
- 风速: {weather_data.get('wind_speed', 'N/A')} km/h
- 天气状况: {weather_data.get('weather_condition', 'N/A')}
- 更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
            return context
        return ""

# 全局AI助手实例
ai_assistant = AIAssistant()