"""
数据库连接和操作模块
"""
import pymysql
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import bcrypt
from core.config import DB_CONFIG
import pandas as pd


class Database:
    """数据库操作类"""
    
    def __init__(self):
        """初始化数据库连接"""
        self.config = DB_CONFIG
        self.engine = None
        self.connection = None
        print("正在初始化数据库连接...")
        
    def create_database(self):
        """创建数据库（如果不存在）"""
        print("正在检查数据库是否存在...")
        try:
            connection = pymysql.connect(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['user'],
                password=self.config['password'],
                charset=self.config['charset'],
                connect_timeout=5,
                ssl={'ca': '/etc/ssl/certs/ca-certificates.crt'}  # 必须添加 SSL
            )
            try:
                with connection.cursor() as cursor:
                    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.config['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
                    connection.commit()
                    print(f"数据库 {self.config['database']} 已准备就绪")
            finally:
                connection.close()
        except pymysql.err.OperationalError as e:
            print(f"数据库连接失败: {e}")

    def connect(self):
        """连接到数据库"""
        if self.engine is None:
            try:
                db_url = f"mysql+pymysql://{self.config['user']}:{self.config['password']}@{self.config['host']}:{self.config['port']}/{self.config['database']}?charset={self.config['charset']}"

                self.engine = create_engine(
                    db_url,
                    echo=False,
                    connect_args={"ssl": {"ca": "/etc/ssl/certs/ca-certificates.crt"}}
                )
                self.connection = self.engine.connect()
                print("数据库连接成功 (已启用 SSL)")
            except Exception as e:
                print(f"数据库引擎创建失败: {e}")
                self.engine = None
                self.connection = None
        return self.connection
    
    def create_tables(self):
        """创建所有必要的表"""
        print("正在创建数据表...")
        
        # 用户表
        user_table = """
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(50) UNIQUE NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            email VARCHAR(100),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP NULL,
            INDEX idx_username (username)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        
        # 天气数据表
        weather_table = """
        CREATE TABLE IF NOT EXISTS weather_data (
            id INT AUTO_INCREMENT PRIMARY KEY,
            city VARCHAR(50) NOT NULL,
            date DATE NOT NULL,
            temperature FLOAT,
            humidity FLOAT,
            wind_speed FLOAT,
            wind_direction VARCHAR(20),
            weather_condition VARCHAR(50),
            pressure FLOAT,
            precipitation FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_city_date (city, date)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        
        # 预测结果表
        forecast_table = """
        CREATE TABLE IF NOT EXISTS forecast_results (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT,
            city VARCHAR(50) NOT NULL,
            model_type VARCHAR(50) NOT NULL,
            forecast_date DATE NOT NULL,
            predicted_temperature FLOAT,
            confidence_interval_lower FLOAT,
            confidence_interval_upper FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            INDEX idx_city_model (city, model_type)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        
        # 上传数据表
        uploaded_data_table = """
        CREATE TABLE IF NOT EXISTS uploaded_data (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT,
            filename VARCHAR(255) NOT NULL,
            data_type VARCHAR(50),
            row_count INT,
            column_count INT,
            upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
        """
        
        try:
            with self.engine.connect() as conn:
                conn.execute(text(user_table))
                conn.execute(text(weather_table))
                conn.execute(text(forecast_table))
                conn.execute(text(uploaded_data_table))
                conn.commit()
                print("所有数据表创建完成")
        except Exception as e:
            print(f"创建表时出错: {e}")
            raise
    
    def hash_password(self, password):
        """密码加密"""
        return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    
    def verify_password(self, password, password_hash):
        """验证密码"""
        return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))
    
    def register_user(self, username, password, email=None):
        """注册新用户"""
        print(f"正在注册用户: {username}")
        password_hash = self.hash_password(password)
        
        query = """
        INSERT INTO users (username, password_hash, email) 
        VALUES (:username, :password_hash, :email)
        """
        
        try:
            with self.engine.connect() as conn:
                conn.execute(text(query), {
                    'username': username,
                    'password_hash': password_hash,
                    'email': email
                })
                conn.commit()
                print(f"用户 {username} 注册成功")
                return True
        except pymysql.IntegrityError:
            print(f"用户名 {username} 已存在")
            return False
        except Exception as e:
            print(f"注册失败: {e}")
            return False
    
    def login_user(self, username, password):
        """用户登录验证"""
        print(f"正在验证用户: {username}")
        
        query = "SELECT id, password_hash FROM users WHERE username = :username"
        
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query), {'username': username})
                user = result.fetchone()
                
                if user and self.verify_password(password, user[1]):
                    # 更新最后登录时间
                    update_query = "UPDATE users SET last_login = NOW() WHERE id = :user_id"
                    conn.execute(text(update_query), {'user_id': user[0]})
                    conn.commit()
                    print(f"用户 {username} 登录成功")
                    return True, user[0]
                else:
                    print("用户名或密码错误")
                    return False, None
        except Exception as e:
            print(f"登录失败: {e}")
            return False, None
    
    def save_weather_data(self, df, table='weather_data_hourly'):
        """保存天气数据到数据库
        
        Args:
            df: DataFrame，包含天气数据
            table: 表名，默认为 weather_data_hourly
        """
        print(f"正在保存天气数据到 {table}...")
        try:
            # 根据表类型进行数据处理
            df_to_save = df.copy()
            
            if table == 'weather_data_hourly':
                # 确保有 datetime 列
                if 'datetime' not in df_to_save.columns:
                    # 尝试从各种可能的列名中查找日期时间列
                    datetime_cols = [col for col in df_to_save.columns 
                                    if any(keyword in col.lower() for keyword in ['time', 'date', '时间', '日期', '北京'])]
                    
                    if datetime_cols:
                        df_to_save['datetime'] = pd.to_datetime(df_to_save[datetime_cols[0]])
                        print(f"使用列 '{datetime_cols[0]}' 作为 datetime")
                        # 删除原始列，避免重复映射
                        df_to_save.drop(columns=datetime_cols, inplace=True)
                    elif 'date' in df_to_save.columns:
                        df_to_save['datetime'] = pd.to_datetime(df_to_save['date'])
                        df_to_save.drop(columns=['date'], inplace=True)
                    elif pd.api.types.is_datetime64_any_dtype(df_to_save.index):
                        df_to_save.reset_index(inplace=True)
                        df_to_save.rename(columns={df_to_save.columns[0]: 'datetime'}, inplace=True)
                    else:
                        raise ValueError("未找到日期时间列，请确保数据中包含时间信息")
                else:
                    # 确保 datetime列是日期时间格式
                    df_to_save['datetime'] = pd.to_datetime(df_to_save['datetime'])
                
                # 列名映射字典（支持中英文）
                columns_map = {
                    'temperature': 'temperature',
                    '温度(°C)': 'temperature',
                    '温度': 'temperature',
                    'temp': 'temperature',
                    'pressure': 'pressure',
                    '气压(hPa)': 'pressure',
                    '气压': 'pressure',
                    'humidity': 'humidity',
                    '相对湿度(%)': 'humidity',
                    '湿度(%)': 'humidity',
                    '湿度': 'humidity',
                    'precipitation_total': 'precipitation_total',
                    '总降水量(mm)': 'precipitation_total',
                    '降水量': 'precipitation_total',
                    'precipitation_rain': 'precipitation_rain',
                    '降雨量(mm)': 'precipitation_rain',
                    '降雨量': 'precipitation_rain',
                    'precipitation_snow': 'precipitation_snow',
                    '降雪量(cm)': 'precipitation_snow',
                    '降雪量': 'precipitation_snow',
                    'wind_speed': 'wind_speed',
                    '风速(km/h)': 'wind_speed',
                    '风速': 'wind_speed',
                    'wind_direction': 'wind_direction',
                    '风向(°)': 'wind_direction',
                    '风向': 'wind_direction',
                    'cloud_cover': 'cloud_cover',
                    '云量(%)': 'cloud_cover',
                    '云量': 'cloud_cover'
                }
                
                # 重命名列（避免重复）
                rename_dict = {}
                for old_col in df_to_save.columns:
                    if old_col in columns_map and columns_map[old_col] not in df_to_save.columns:
                        rename_dict[old_col] = columns_map[old_col]
                
                if rename_dict:
                    df_to_save.rename(columns=rename_dict, inplace=True)
                    print(f"列名映射: {rename_dict}")
                
                # 只保留数据库表中存在的列
                valid_columns = ['datetime', 'temperature', 'pressure', 'humidity', 
                               'precipitation_total', 'precipitation_rain', 'precipitation_snow',
                               'wind_speed', 'wind_direction', 'cloud_cover']
                
                available_columns = [col for col in valid_columns if col in df_to_save.columns]
                df_to_save = df_to_save[available_columns]
                
                print(f"准备保存的列: {available_columns}")
                print(f"数据预览:\n{df_to_save.head()}")
            
            # 保存数据，如果存在则忽略（避免重复错误）
            try:
                df_to_save.to_sql(table, self.engine, if_exists='append', 
                                 index=False, method='multi', chunksize=1000)
                print(f"✅ 成功保存 {len(df_to_save)} 条天气数据")
                return True
            except Exception as insert_error:
                # 如果是重复键错误，尝试逐条插入
                if 'Duplicate entry' in str(insert_error) or '1062' in str(insert_error):
                    print("检测到重复数据，尝试逐条插入...")
                    success_count = 0
                    duplicate_count = 0
                    
                    for idx, row in df_to_save.iterrows():
                        try:
                            pd.DataFrame([row]).to_sql(table, self.engine, 
                                                       if_exists='append', index=False)
                            success_count += 1
                        except:
                            duplicate_count += 1
                    
                    print(f"✅ 成功插入 {success_count} 条，跳过重复 {duplicate_count} 条")
                    return True
                else:
                    raise insert_error
                    
        except Exception as e:
            print(f"❌ 保存天气数据失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def aggregate_hourly_to_daily(self, df):
        """将小时级数据聚合为天级数据并保存到 weather_data_daily 表
        
        Args:
            df: 包含小时级数据的DataFrame
        
        Returns:
            int: 成功聚合的天数
        """
        print("正在将小时数据聚合到天表...")
        
        try:
            df_copy = df.copy()
            
            # 查找日期时间列
            datetime_col = None
            for col in df_copy.columns:
                if any(keyword in col.lower() for keyword in ['datetime', 'time', 'date', '时间', '北京']):
                    datetime_col = col
                    break
            
            if datetime_col is None:
                print("❌ 未找到日期时间列，无法聚合")
                return 0
            
            # 转换日期时间并提取日期
            df_copy['_date'] = pd.to_datetime(df_copy[datetime_col]).dt.date
            
            # 查找温度列
            temp_col = None
            for col in df_copy.columns:
                if col in ['temperature', '温度(°C)', '温度', 'temp']:
                    temp_col = col
                    break
            
            if temp_col is None:
                print("❌ 未找到温度列，无法聚合")
                return 0
            
            # 查找其他可用列
            humidity_col = None
            for col in df_copy.columns:
                if col in ['humidity', '相对湿度(%)', '湿度(%)', '湿度']:
                    humidity_col = col
                    break
            
            pressure_col = None
            for col in df_copy.columns:
                if col in ['pressure', '气压(hPa)', '气压']:
                    pressure_col = col
                    break
            
            wind_col = None
            for col in df_copy.columns:
                if col in ['wind_speed', '风速(km/h)', '风速']:
                    wind_col = col
                    break
            
            precip_col = None
            for col in df_copy.columns:
                if col in ['precipitation_total', '降水量(mm)', '降水']:
                    precip_col = col
                    break
            
            # 按天聚合
            agg_dict = {
                temp_col: ['min', 'max', 'mean']
            }
            if humidity_col:
                agg_dict[humidity_col] = 'mean'
            if pressure_col:
                agg_dict[pressure_col] = 'mean'
            if wind_col:
                agg_dict[wind_col] = 'mean'
            if precip_col:
                agg_dict[precip_col] = 'sum'
            
            daily_stats = df_copy.groupby('_date').agg(agg_dict).reset_index()
            
            # 重命名列以匹配数据库表结构
            daily_stats.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col for col in daily_stats.columns]
            
            # 创建保存的DataFrame
            daily_df = pd.DataFrame()
            daily_df['date'] = daily_stats['_date']
            daily_df['temp_min'] = daily_stats.get(f'{temp_col}_min', daily_stats.get(temp_col + '_min'))
            daily_df['temp_max'] = daily_stats.get(f'{temp_col}_max', daily_stats.get(temp_col + '_max'))
            daily_df['temp_avg'] = daily_stats.get(f'{temp_col}_mean', daily_stats.get(temp_col + '_mean'))
            
            if humidity_col and f'{humidity_col}_mean' in daily_stats.columns:
                daily_df['humidity_avg'] = daily_stats[f'{humidity_col}_mean']
            elif humidity_col and humidity_col in daily_stats.columns:
                daily_df['humidity_avg'] = daily_stats[humidity_col]
            
            if pressure_col and f'{pressure_col}_mean' in daily_stats.columns:
                daily_df['pressure_avg'] = daily_stats[f'{pressure_col}_mean']
            elif pressure_col and pressure_col in daily_stats.columns:
                daily_df['pressure_avg'] = daily_stats[pressure_col]
            
            if wind_col and f'{wind_col}_mean' in daily_stats.columns:
                daily_df['wind_speed_avg'] = daily_stats[f'{wind_col}_mean']
            elif wind_col and wind_col in daily_stats.columns:
                daily_df['wind_speed_avg'] = daily_stats[wind_col]
            
            if precip_col and f'{precip_col}_sum' in daily_stats.columns:
                daily_df['precipitation_total'] = daily_stats[f'{precip_col}_sum']
            elif precip_col and precip_col in daily_stats.columns:
                daily_df['precipitation_total'] = daily_stats[precip_col]
            
            print(f"聚合后的天数据:\n{daily_df.head()}")
            
            # 保存到天表，使用逐条插入并更新的方式
            success_count = 0
            update_count = 0
            
            for idx, row in daily_df.iterrows():
                try:
                    # 尝试插入
                    pd.DataFrame([row]).to_sql('weather_data_daily', self.engine, 
                                               if_exists='append', index=False)
                    success_count += 1
                except Exception as e:
                    if 'Duplicate entry' in str(e) or '1062' in str(e):
                        # 如果重复，更新记录
                        try:
                            update_sql = text("""
                                UPDATE weather_data_daily 
                                SET temp_min = :temp_min, temp_max = :temp_max, temp_avg = :temp_avg,
                                    humidity_avg = :humidity_avg, pressure_avg = :pressure_avg,
                                    wind_speed_avg = :wind_speed_avg
                                WHERE date = :date
                            """)
                            with self.engine.connect() as conn:
                                conn.execute(update_sql, {
                                    'date': row['date'],
                                    'temp_min': row.get('temp_min'),
                                    'temp_max': row.get('temp_max'),
                                    'temp_avg': row.get('temp_avg'),
                                    'humidity_avg': row.get('humidity_avg'),
                                    'pressure_avg': row.get('pressure_avg'),
                                    'wind_speed_avg': row.get('wind_speed_avg')
                                })
                                conn.commit()
                            update_count += 1
                        except Exception as update_error:
                            print(f"更新天数据失败: {update_error}")
                    else:
                        print(f"插入天数据失败: {e}")
            
            total = success_count + update_count
            print(f"✅ 天数据聚合完成：新增 {success_count} 天，更新 {update_count} 天")
            return total
            
        except Exception as e:
            print(f"❌ 聚合天数据失败: {e}")
            import traceback
            traceback.print_exc()
            return 0
    
    def save_forecast_result(self, user_id, city, model_type, forecast_df):
        """保存预测结果"""
        print(f"正在保存预测结果 (模型: {model_type})...")
        try:
            forecast_df['user_id'] = user_id
            forecast_df['city'] = city
            forecast_df['model_type'] = model_type
            forecast_df.to_sql('forecast_results', self.engine, if_exists='append', index=False)
            print(f"成功保存 {len(forecast_df)} 条预测结果")
            return True
        except Exception as e:
            print(f"保存预测结果失败: {e}")
            return False
    
    def get_weather_data(self, city='洛阳', limit=None):
        """获取历史天气数据"""
        print(f"正在获取 {city} 的历史天气数据...")
        query = f"SELECT * FROM weather_data WHERE city = :city ORDER BY date DESC"
        if limit:
            query += f" LIMIT {limit}"
        
        try:
            df = pd.read_sql(query, self.engine, params={'city': city})
            print(f"成功获取 {len(df)} 条历史数据")
            return df
        except Exception as e:
            print(f"获取天气数据失败: {e}")
            return pd.DataFrame()
    
    def close(self):
        """关闭数据库连接"""
        if self.connection:
            self.connection.close()
            print("数据库连接已关闭")


# 全局数据库实例
db = Database()


def init_database():
    """初始化数据库"""
    print("=== 开始初始化数据库系统 ===")
    db.create_database()
    db.connect()
    db.create_tables()
    print("=== 数据库系统初始化完成 ===")
    return db
