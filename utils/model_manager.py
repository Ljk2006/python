"""
模型管理模块 - 负责模型的保存、加载和管理
"""
import pickle
import os
import json
from datetime import datetime
import pandas as pd


class ModelManager:
    """模型管理器 - 处理模型的持久化"""
    
    def __init__(self, models_dir='models'):
        """初始化模型管理器"""
        self.models_dir = models_dir
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
            print(f"创建模型存储目录: {models_dir}")
    
    def save_model(self, model, model_type, params=None, metrics=None):
        """
        保存模型到PKL文件
        
        Args:
            model: 训练好的模型对象
            model_type: 模型类型 (随机森林/Prophet/LSTM)
            params: 模型参数字典
            metrics: 评估指标字典
        
        Returns:
            str: 保存的文件路径
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_type}_{timestamp}.pkl"
        filepath = os.path.join(self.models_dir, filename)
        
        # 准备保存的数据
        model_data = {
            'model': model,
            'model_type': model_type,
            'params': params,
            'metrics': metrics,
            'created_at': datetime.now().isoformat(),
            'version': '1.0'
        }
        
        # 保存为PKL文件
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"模型已保存: {filepath}")
        
        # 同时保存元数据为JSON（方便查看）
        meta_filepath = filepath.replace('.pkl', '_meta.json')
        meta_data = {
            'model_type': model_type,
            'params': params,
            'metrics': metrics,
            'created_at': model_data['created_at'],
            'file_path': filepath
        }
        with open(meta_filepath, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)
        
        return filepath
    
    def load_model(self, filepath):
        """
        从PKL文件加载模型
        
        Args:
            filepath: 模型文件路径
        
        Returns:
            dict: 包含模型和元数据的字典
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        print(f"模型已加载: {filepath}")
        print(f"模型类型: {model_data['model_type']}")
        if model_data.get('metrics'):
            print(f"模型指标: {model_data['metrics']}")
        
        return model_data
    
    def list_models(self, model_type=None):
        """
        列出所有保存的模型
        
        Args:
            model_type: 可选，筛选特定类型的模型
        
        Returns:
            list: 模型文件信息列表
        """
        models = []
        
        for filename in os.listdir(self.models_dir):
            if filename.endswith('.pkl'):
                filepath = os.path.join(self.models_dir, filename)
                meta_filepath = filepath.replace('.pkl', '_meta.json')
                
                # 读取元数据
                if os.path.exists(meta_filepath):
                    with open(meta_filepath, 'r', encoding='utf-8') as f:
                        meta = json.load(f)
                    
                    # 筛选模型类型
                    if model_type is None or meta.get('model_type') == model_type:
                        models.append({
                            'filename': filename,
                            'filepath': filepath,
                            **meta
                        })
        
        # 按创建时间排序
        models.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        
        return models
    
    def get_latest_model(self, model_type):
        """
        获取最新的指定类型模型
        
        Args:
            model_type: 模型类型
        
        Returns:
            dict: 模型数据，如果不存在返回None
        """
        models = self.list_models(model_type)
        
        if not models:
            return None
        
        latest_model_path = models[0]['filepath']
        return self.load_model(latest_model_path)
    
    def delete_model(self, filepath):
        """删除模型文件"""
        if os.path.exists(filepath):
            os.remove(filepath)
            # 同时删除元数据
            meta_filepath = filepath.replace('.pkl', '_meta.json')
            if os.path.exists(meta_filepath):
                os.remove(meta_filepath)
            print(f"模型已删除: {filepath}")
            return True
        return False


# 全局模型管理器实例
model_manager = ModelManager()

