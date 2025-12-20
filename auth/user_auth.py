"""
用户认证模块
"""
import streamlit as st
from core.database import db


def init_session_state():
    """初始化session状态"""
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'username' not in st.session_state:
        st.session_state.username = None
    if 'user_id' not in st.session_state:
        st.session_state.user_id = None


def login_page():
    """登录页面 - 简洁的7:3布局"""
    print("正在显示登录/注册页面")
    
    # 初始化页面状态
    if 'show_register' not in st.session_state:
        st.session_state.show_register = False
    
    # 检查数据库是否可用
    db_available = st.session_state.get('db_initialized', False)
    
    # 自定义CSS样式
    st.markdown("""
        <style>
        /* 隐藏默认padding */
        .block-container {
            padding: 1rem !important;
            max-width: 100% !important;
        }
        
        header {
            visibility: hidden;
        }
        
        /* 按钮样式 */
        .stButton > button {
            width: 100%;
            background-color: #66BB6A !important;
            color: white !important;
            border-radius: 8px;
            font-weight: bold;
            transition: all 0.3s;
        }
        
        .stButton > button:hover {
            background-color: #4CAF50 !important;
            box-shadow: 0 4px 8px rgba(76, 175, 80, 0.3);
        }
        </style>
    """, unsafe_allow_html=True)
    
    # 如果数据库不可用，显示警告并提供游客模式
    if not db_available:
        st.warning("⚠️ 数据库连接不可用，部分功能将受限")
        st.info("💡 您可以使用游客模式继续体验系统功能")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("游客模式进入", type="primary", use_container_width=True):
                st.session_state.logged_in = True
                st.session_state.username = "游客"
                st.session_state.user_id = None
                print("用户以游客模式登录")
                st.rerun()
        with col2:
            if st.button("重试连接数据库", use_container_width=True):
                if 'db_initialized' in st.session_state:
                    del st.session_state.db_initialized
                if 'db_error' in st.session_state:
                    del st.session_state.db_error
                st.rerun()
        return
    
    # 使用Streamlit原生列布局：7:3
    left_col, right_col = st.columns([7, 3])
    
    # 左侧：系统介绍
    with left_col:
        st.markdown("""
            <div style="
                background: linear-gradient(135deg, #81C784 0%, #66BB6A 100%);
                color: white;
                padding: 4rem 3rem;
                border-radius: 10px;
                height: 85vh;
                display: flex;
                flex-direction: column;
                justify-content: center;
            ">
                <h1 style="font-size: 2.8rem; margin-bottom: 1rem;">🌤️ 天气预测系统</h1>
                <p style="font-size: 1.2rem; line-height: 1.8; margin-bottom: 2rem;">
                    智能化天气预测与数据分析平台<br>
                    让数据驱动您的决策
                </p>
                <div style="margin: 2rem 0;">
                    <p style="font-size: 1.05rem; margin: 0.6rem 0;">✓ 多种天气预测模型（随机森林、LSTM、Prophet）</p>
                    <p style="font-size: 1.05rem; margin: 0.6rem 0;">✓ 实时天气数据可视化展示</p>
                    <p style="font-size: 1.05rem; margin: 0.6rem 0;">✓ 全国主要城市天气查询</p>
                    <p style="font-size: 1.05rem; margin: 0.6rem 0;">✓ 专业的数据分析与处理工具</p>
                    <p style="font-size: 1.05rem; margin: 0.6rem 0;">✓ 交互式图表与地图可视化</p>
                </div>
                <p style="font-size: 0.95rem; opacity: 0.85; margin-top: 2rem;">
                    💡 提示：注册账号即可免费使用所有功能
                </p>
            </div>
        """, unsafe_allow_html=True)
    
    # 右侧：登录/注册表单
    with right_col:
        # 添加顶部间距以居中对齐
        st.markdown("<div style='height: 10vh;'></div>", unsafe_allow_html=True)
        
        if not st.session_state.show_register:
            # 登录表单
            st.markdown("<h2 style='color: #2E7D32; text-align: center; margin-bottom: 1.5rem;'>用户登录</h2>", unsafe_allow_html=True)
                
            login_username = st.text_input("用户名", key="login_username", placeholder="请输入用户名")
            login_password = st.text_input("密码", type="password", key="login_password", placeholder="请输入密码")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # 登录和注册按钮并排
            col1, col2 = st.columns(2)
            with col1:
                if st.button("立即登录", type="primary", key="login_btn", use_container_width=True):
                    if login_username and login_password:
                        print(f"用户尝试登录: {login_username}")
                        with st.spinner("正在验证登录信息..."):
                            success, user_id = db.login_user(login_username, login_password)
                            if success:
                                st.session_state.logged_in = True
                                st.session_state.username = login_username
                                st.session_state.user_id = user_id
                                print(f"用户 {login_username} 已成功登录")
                                st.success(f"✅ 欢迎回来，{login_username}！")
                                st.balloons()
                                import time
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error("❌ 用户名或密码错误！")
                    else:
                        st.warning("⚠️ 请输入用户名和密码！")
            with col2:
                if st.button("点击注册", key="switch_to_register", use_container_width=True):
                    st.session_state.show_register = True
                    st.rerun()
        
        else:
            # 注册表单
            st.markdown("<h2 style='color: #2E7D32; text-align: center; margin-bottom: 1.5rem;'>注册新账户</h2>", unsafe_allow_html=True)
                
            reg_username = st.text_input("用户名", key="reg_username", placeholder="请输入用户名")
            reg_email = st.text_input("邮箱（可选）", key="reg_email", placeholder="请输入邮箱")
            reg_password = st.text_input("密码", type="password", key="reg_password", placeholder="至少6位密码")
            reg_password_confirm = st.text_input("确认密码", type="password", key="reg_password_confirm", placeholder="再次输入密码")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # 注册和返回按钮并排
            col1, col2 = st.columns(2)
            with col1:
                if st.button("立即注册", type="primary", key="register_btn", use_container_width=True):
                    if reg_username and reg_password:
                        if reg_password != reg_password_confirm:
                            st.error("❌ 两次输入的密码不一致！")
                        elif len(reg_password) < 6:
                            st.error("❌ 密码长度至少6位！")
                        else:
                            print(f"新用户尝试注册: {reg_username}")
                            with st.spinner("正在注册账户..."):
                                success = db.register_user(reg_username, reg_password, reg_email)
                                if success:
                                    st.success("✅ 注册成功！请使用新账户登录。")
                                    print(f"新用户 {reg_username} 注册成功")
                                    st.balloons()
                                    import time
                                    time.sleep(1.5)
                                    st.session_state.show_register = False
                                    st.rerun()
                                else:
                                    st.error("❌ 用户名已存在，请更换用户名！")
                    else:
                        st.warning("⚠️ 请填写用户名和密码！")
            with col2:
                if st.button("返回登录", key="switch_to_login", use_container_width=True):
                    st.session_state.show_register = False
                    st.rerun()


def logout():
    """退出登录"""
    print(f"用户 {st.session_state.username} 退出登录")
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.user_id = None
    st.rerun()


def require_login():
    """检查登录状态装饰器"""
    if not st.session_state.logged_in:
        st.warning("请先登录！")
        return False
    return True
