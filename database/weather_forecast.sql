-- 洛阳天气预测系统数据库

-- 创建数据库
CREATE DATABASE IF NOT EXISTS weather_forecast CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE weather_forecast;

-- 用户表
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    email VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP NULL,
    INDEX idx_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='用户信息表';

-- 小时级天气数据表（存储历史数据）
CREATE TABLE IF NOT EXISTS weather_data_hourly (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    datetime DATETIME NOT NULL COMMENT '北京时间',
    temperature DECIMAL(6,2) COMMENT '温度(°C)',
    pressure DECIMAL(7,2) COMMENT '气压(hPa)',
    humidity DECIMAL(5,2) COMMENT '相对湿度(%)',
    precipitation_total DECIMAL(6,2) COMMENT '总降水量(mm)',
    precipitation_rain DECIMAL(6,2) COMMENT '降雨量(mm)',
    precipitation_snow DECIMAL(6,2) COMMENT '降雪量(cm)',
    wind_speed DECIMAL(6,2) COMMENT '风速(km/h)',
    wind_direction DECIMAL(6,2) COMMENT '风向(°)',
    cloud_cover DECIMAL(5,2) COMMENT '云量(%)',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY idx_datetime (datetime),
    INDEX idx_temperature (temperature)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='小时级天气数据表';

-- 天级天气数据表（聚合数据）
CREATE TABLE IF NOT EXISTS weather_data_daily (
    id INT AUTO_INCREMENT PRIMARY KEY,
    date DATE NOT NULL COMMENT '日期',
    temp_min DECIMAL(6,2) COMMENT '最低温度(°C)',
    temp_max DECIMAL(6,2) COMMENT '最高温度(°C)',
    temp_avg DECIMAL(6,2) COMMENT '平均温度(°C)',
    humidity_avg DECIMAL(5,2) COMMENT '平均湿度(%)',
    pressure_avg DECIMAL(7,2) COMMENT '平均气压(hPa)',
    wind_speed_avg DECIMAL(6,2) COMMENT '平均风速(km/h)',
    precipitation_total DECIMAL(6,2) COMMENT '总降水量(mm)',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY idx_date (date),
    INDEX idx_temp_avg (temp_avg)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='天级天气数据表';

-- 预测结果表（小时级）
CREATE TABLE IF NOT EXISTS forecast_hourly (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    model_type VARCHAR(50) NOT NULL COMMENT '模型类型',
    forecast_datetime DATETIME NOT NULL COMMENT '预测时间点',
    predicted_temperature DECIMAL(6,2) COMMENT '预测温度',
    predicted_humidity DECIMAL(5,2) COMMENT '预测湿度',
    predicted_pressure DECIMAL(7,2) COMMENT '预测气压',
    confidence_lower DECIMAL(6,2) COMMENT '置信区间下界',
    confidence_upper DECIMAL(6,2) COMMENT '置信区间上界',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_model_datetime (model_type, forecast_datetime)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='小时级预测结果表';

-- 预测结果表（天级）
CREATE TABLE IF NOT EXISTS forecast_daily (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    model_type VARCHAR(50) NOT NULL COMMENT '模型类型',
    forecast_date DATE NOT NULL COMMENT '预测日期',
    predicted_temp_min DECIMAL(6,2) COMMENT '预测最低温度',
    predicted_temp_max DECIMAL(6,2) COMMENT '预测最高温度',
    predicted_temp_avg DECIMAL(6,2) COMMENT '预测平均温度',
    confidence_lower DECIMAL(6,2) COMMENT '置信区间下界',
    confidence_upper DECIMAL(6,2) COMMENT '置信区间上界',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_model_date (model_type, forecast_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='天级预测结果表';

-- 模型训练记录表
CREATE TABLE IF NOT EXISTS model_training_log (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    model_type VARCHAR(50) NOT NULL COMMENT '模型类型',
    model_params TEXT COMMENT '模型参数（JSON格式）',
    training_data_size INT COMMENT '训练数据量',
    mae DECIMAL(10,4) COMMENT 'MAE评估指标',
    rmse DECIMAL(10,4) COMMENT 'RMSE评估指标',
    mape DECIMAL(10,4) COMMENT 'MAPE评估指标',
    model_file_path VARCHAR(255) COMMENT '模型文件路径',
    training_time INT COMMENT '训练耗时(秒)',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_model_type (model_type),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='模型训练记录表';

-- 上传数据表
CREATE TABLE IF NOT EXISTS uploaded_data (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT,
    filename VARCHAR(255) NOT NULL,
    data_type VARCHAR(50) COMMENT '数据类型',
    row_count INT COMMENT '数据行数',
    column_count INT COMMENT '数据列数',
    columns_info TEXT COMMENT '列信息（JSON格式）',
    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_user_upload (user_id, upload_time)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='上传数据记录表';

-- 创建视图：最近30天的天气统计
CREATE OR REPLACE VIEW v_recent_weather_stats AS
SELECT
    DATE(datetime) as date,
    MIN(temperature) as temp_min,
    MAX(temperature) as temp_max,
    AVG(temperature) as temp_avg,
    AVG(humidity) as humidity_avg,
    AVG(pressure) as pressure_avg,
    AVG(wind_speed) as wind_speed_avg,
    SUM(precipitation_total) as precipitation_total
FROM weather_data_hourly
WHERE datetime >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
GROUP BY DATE(datetime)
ORDER BY date DESC;

-- 创建存储过程：从小时数据聚合到天数据
DELIMITER //
CREATE PROCEDURE aggregate_daily_weather()
BEGIN
    INSERT INTO weather_data_daily (date, temp_min, temp_max, temp_avg, humidity_avg, pressure_avg, wind_speed_avg, precipitation_total)
    SELECT
        DATE(datetime) as date,
        MIN(temperature) as temp_min,
        MAX(temperature) as temp_max,
        AVG(temperature) as temp_avg,
        AVG(humidity) as humidity_avg,
        AVG(pressure) as pressure_avg,
        AVG(wind_speed) as wind_speed_avg,
        SUM(precipitation_total) as precipitation_total
    FROM weather_data_hourly
    WHERE DATE(datetime) NOT IN (SELECT date FROM weather_data_daily)
    GROUP BY DATE(datetime)
    ON DUPLICATE KEY UPDATE
        temp_min = VALUES(temp_min),
        temp_max = VALUES(temp_max),
        temp_avg = VALUES(temp_avg),
        humidity_avg = VALUES(humidity_avg),
        pressure_avg = VALUES(pressure_avg),
        wind_speed_avg = VALUES(wind_speed_avg),
        precipitation_total = VALUES(precipitation_total);
END //
DELIMITER ;

-- 插入默认管理员账户（密码：admin123，需要在程序中使用bcrypt加密）
-- 这个SQL只是示例，实际密码哈希需要通过Python程序生成
-- INSERT INTO users (username, password_hash, email) VALUES ('admin', '$2b$12$...', 'admin@weather.com');

-- 添加注释
ALTER TABLE weather_data_hourly COMMENT='存储历史天气数据';
ALTER TABLE weather_data_daily COMMENT='存储按天聚合的天气数据';
ALTER TABLE forecast_hourly COMMENT='存储小时级预测结果，最多预测未来24小时';
ALTER TABLE forecast_daily COMMENT='存储天级预测结果，可预测未来30天';
ALTER TABLE model_training_log COMMENT='记录所有模型训练历史，包含评估指标和模型文件路径';
