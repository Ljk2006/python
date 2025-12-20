"""
数据处理和分析模块
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


class DataProcessor:
    """数据处理类"""
    
    def __init__(self):
        self.data = None
        self.cleaned_data = None
        print("数据处理器初始化完成")
    
    def load_csv(self, file):
        """加载CSV文件"""
        print("正在加载CSV文件...")
        try:
            self.data = pd.read_csv(file)
            print(f"成功加载数据，共 {len(self.data)} 行，{len(self.data.columns)} 列")
            return self.data
        except Exception as e:
            print(f"加载CSV文件失败: {e}")
            return None
    
    def clean_data(self, df=None, fill_method='mean'):
        """数据清洗：处理缺失值和异常值"""
        print("正在进行数据清洗...")
        
        if df is None:
            df = self.data.copy()
        else:
            df = df.copy()
        
        initial_rows = len(df)
        
        # 1. 处理缺失值
        missing_count = df.isnull().sum().sum()
        print(f"发现 {missing_count} 个缺失值")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        if fill_method == 'mean':
            df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())
        elif fill_method == 'median':
            df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        elif fill_method == 'forward':
            df = df.fillna(method='ffill')
        elif fill_method == 'drop':
            df = df.dropna()
        
        # 2. 处理异常值（使用IQR方法）
        for col in numeric_columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 将异常值替换为边界值
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        final_rows = len(df)
        print(f"数据清洗完成，保留 {final_rows}/{initial_rows} 行数据")
        
        self.cleaned_data = df
        return df
    
    def calculate_moving_average(self, df, column, window=7):
        """计算移动平均线"""
        print(f"正在计算 {column} 的 {window} 天移动平均...")
        if window > len(df):
            print(f"警告: 窗口大小({window})大于数据长度({len(df)})，使用数据长度作为窗口")
            window = len(df) - 1
        df[f'{column}_MA{window}'] = df[column].rolling(window=window).mean()
        print("移动平均计算完成")
        return df
    
    def calculate_temperature_change(self, df, column='temperature'):
        """计算温度变化率"""
        print(f"正在计算 {column} 的变化率...")
        df[f'{column}_change'] = df[column].diff()
        df[f'{column}_change_pct'] = df[column].pct_change() * 100
        print("温度变化率计算完成")
        return df
    
    def calculate_heat_index(self, df, temp_col='temperature', humidity_col='humidity'):
        """计算体感温度指数"""
        print("正在计算体感温度指数...")
        # 简化的体感温度公式
        temp = df[temp_col]
        humidity = df[humidity_col]
        
        # 体感温度 = 温度 + 0.5555 * (湿度百分比/100 * 6.11 * exp(5417.7530 * (1/273.16 - 1/(273.15+温度))) - 10)
        df['heat_index'] = temp + (humidity / 100 - 0.1) * (temp - 20) * 0.3
        print("体感温度指数计算完成")
        return df
    
    def calculate_daily_stats(self, df, datetime_col='datetime'):
        """按天聚合统计数据（支持中英文列名）"""
        print("正在计算每日统计数据...")
        df_copy = df.copy()
        df_copy['date'] = pd.to_datetime(df_copy[datetime_col]).dt.date
        
        # 列名映射：支持中英文
        column_map = {
            'temperature': ['temperature', '温度(°C)', '温度', 'temp'],
            'humidity': ['humidity', '相对湿度(%)', '湿度(%)', '湿度', 'relative_humidity'],
            'pressure': ['pressure', '气压(hPa)', '气压', 'pressure_msl'],
            'wind_speed': ['wind_speed', '风速(km/h)', '风速', 'wind']
        }
        
        # 查找实际存在的列名
        def find_column(possible_names):
            for name in possible_names:
                if name in df_copy.columns:
                    return name
            return None
        
        temp_col = find_column(column_map['temperature'])
        humidity_col = find_column(column_map['humidity'])
        pressure_col = find_column(column_map['pressure'])
        wind_col = find_column(column_map['wind_speed'])
        
        # 构建聚合字典（只包含存在的列）
        agg_dict = {}
        result_columns = ['date']
        
        if temp_col:
            agg_dict[temp_col] = ['min', 'max', 'mean', 'std']
            result_columns.extend(['temp_min', 'temp_max', 'temp_avg', 'temp_std'])
        
        if humidity_col:
            agg_dict[humidity_col] = 'mean'
            result_columns.append('humidity_avg')
        
        if pressure_col:
            agg_dict[pressure_col] = 'mean'
            result_columns.append('pressure_avg')
        
        if wind_col:
            agg_dict[wind_col] = 'mean'
            result_columns.append('wind_speed_avg')
        
        if not agg_dict:
            print("警告：未找到可聚合的数值列")
            # 尝试聚合所有数值列
            numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
            if 'date' in numeric_cols:
                numeric_cols.remove('date')
            for col in numeric_cols[:4]:  # 最多取4列
                agg_dict[col] = 'mean'
                result_columns.append(f'{col}_avg')
        
        daily_stats = df_copy.groupby('date').agg(agg_dict).reset_index()
        
        # 扁平化多级列名
        if isinstance(daily_stats.columns, pd.MultiIndex):
            daily_stats.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                                   for col in daily_stats.columns]
        
        # 重命名列
        new_columns = {}
        col_idx = 0
        for col in daily_stats.columns:
            if col == 'date':
                continue
            if col_idx < len(result_columns) - 1:
                new_columns[col] = result_columns[col_idx + 1]
                col_idx += 1
        
        daily_stats.rename(columns=new_columns, inplace=True)
        
        print(f"每日统计数据计算完成，共 {len(daily_stats)} 天")
        return daily_stats
    
    def get_statistics(self, df=None):
        """获取数据统计摘要"""
        print("正在生成统计摘要...")
        
        if df is None:
            df = self.cleaned_data if self.cleaned_data is not None else self.data
        
        stats = df.describe()
        print("统计摘要生成完成")
        return stats


class DataVisualizer:
    """数据可视化类"""
    
    @staticmethod
    def plot_time_series(df, date_col, value_col, title="时间序列图"):
        """绘制时间序列图"""
        print(f"正在绘制时间序列图: {title}")
        
        # 处理value_col可能是列表的情况
        if isinstance(value_col, list):
            # 多条线图
            fig = go.Figure()
            for col in value_col:
                if col in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df[date_col],
                        y=df[col],
                        mode='lines',
                        name=col,
                        line=dict(width=2)
                    ))
            fig.update_layout(
                title=title,
                xaxis_title="日期",
                yaxis_title="温度 (°C)",
                hovermode='x unified',
                template='plotly_white'
            )
        else:
            # 单条线图
            fig = px.line(df, x=date_col, y=value_col, title=title)
            fig.update_layout(
                xaxis_title="日期",
                yaxis_title=value_col,
                hovermode='x unified'
            )
        
        print("时间序列图绘制完成")
        return fig
    
    @staticmethod
    def plot_heatmap(df, title="相关性热力图"):
        """绘制相关性热力图"""
        print("正在绘制相关性热力图...")
        
        # 只选择数值列
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="特征",
            yaxis_title="特征"
        )
        
        print("相关性热力图绘制完成")
        return fig
    
    @staticmethod
    def plot_distribution(df, column, title="分布图"):
        """绘制数据分布图"""
        print(f"正在绘制分布图: {column}")
        
        fig = go.Figure()
        
        # 直方图
        fig.add_trace(go.Histogram(
            x=df[column],
            name='分布',
            nbinsx=30,
            opacity=0.7
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=column,
            yaxis_title="频数",
            showlegend=True
        )
        
        print("分布图绘制完成")
        return fig
    
    @staticmethod
    def plot_clustering(df, n_clusters=3):
        """绘制三维聚类分析图"""
        print(f"正在进行K-means聚类分析 (K={n_clusters})...")
        
        # 只选择数值列
        numeric_df = df.select_dtypes(include=[np.number]).dropna()
        
        if len(numeric_df.columns) < 2:
            print("数据列不足，无法进行聚类")
            return None
        
        # 标准化
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df)
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(scaled_data)
        
        # 使用三个主成分进行三维可视化
        from sklearn.decomposition import PCA
        n_components = min(3, scaled_data.shape[1])
        pca = PCA(n_components=n_components)
        pca_data = pca.fit_transform(scaled_data)
        
        # 创建数据框
        plot_df = pd.DataFrame({
            'PC1': pca_data[:, 0],
            'PC2': pca_data[:, 1],
            'PC3': pca_data[:, 2] if n_components >= 3 else 0,
            'Cluster': clusters.astype(str)
        })
        
        # 创建三维散点图
        fig = px.scatter_3d(
            plot_df,
            x='PC1',
            y='PC2',
            z='PC3',
            color='Cluster',
            title=f"K-Means 三维聚类分析 (K={n_clusters})",
            labels={'PC1': '主成分1', 'PC2': '主成分2', 'PC3': '主成分3'},
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        
        # 设置大图和更好的视觉效果
        fig.update_layout(
            height=700,
            scene=dict(
                xaxis_title='主成分1',
                yaxis_title='主成分2',
                zaxis_title='主成分3',
            ),
            legend_title="聚类",
            margin=dict(l=0, r=0, t=40, b=0)
        )
        
        fig.update_traces(marker=dict(size=5, opacity=0.8))
        
        print("聚类分析完成")
        return fig
    
    @staticmethod
    def plot_box(df, columns, title="箱线图"):
        """绘制箱线图"""
        print("正在绘制箱线图...")
        
        fig = go.Figure()
        
        for col in columns:
            if col in df.columns:
                fig.add_trace(go.Box(y=df[col], name=col))
        
        fig.update_layout(
            title=title,
            yaxis_title="数值",
            showlegend=True
        )
        
        print("箱线图绘制完成")
        return fig
    
    @staticmethod
    def plot_comparison(actual, predicted, dates=None, title="预测对比图"):
        """绘制实际值与预测值对比图"""
        print("正在绘制预测对比图...")
        
        if dates is None:
            dates = list(range(len(actual)))
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=actual,
            mode='lines+markers',
            name='实际值',
            line=dict(color='blue')
        ))
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=predicted,
            mode='lines+markers',
            name='预测值',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="日期",
            yaxis_title="温度 (°C)",
            hovermode='x unified'
        )
        
        print("预测对比图绘制完成")
        return fig
    
    @staticmethod
    def plot_forecast_with_confidence(dates, forecast, lower_bound, upper_bound, title="预测结果（含置信区间）"):
        """绘制带置信区间的预测图"""
        print("正在绘制带置信区间的预测图...")
        
        fig = go.Figure()
        
        # 预测值
        fig.add_trace(go.Scatter(
            x=dates,
            y=forecast,
            mode='lines+markers',
            name='预测值',
            line=dict(color='red')
        ))
        
        # 置信区间上界
        fig.add_trace(go.Scatter(
            x=dates,
            y=upper_bound,
            mode='lines',
            name='上界',
            line=dict(width=0),
            showlegend=False
        ))
        
        # 置信区间下界
        fig.add_trace(go.Scatter(
            x=dates,
            y=lower_bound,
            mode='lines',
            name='置信区间',
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(width=0)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="日期",
            yaxis_title="温度 (°C)",
            hovermode='x unified'
        )
        
        print("带置信区间的预测图绘制完成")
        return fig
