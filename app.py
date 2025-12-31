"""
Streamlit App: LLM-Powered Dynamic Data Visualization & Prediction
Beautiful UI with insightful AI-generated visualizations and ML predictions.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from dotenv import load_dotenv

# Import visualization functions
from visualization import (
    get_comprehensive_data_profile,
    get_llm_visualization_plan,
    generate_dynamic_visualization,
    COLORS
)

# Import prediction functions
from predictionModel import (
    preprocess_for_prediction,
    train_multiple_models,
    get_best_model,
    get_reliability_rating,
    plot_model_comparison,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_feature_importance,
    plot_prediction_trend
)

load_dotenv()
warnings.filterwarnings('ignore')

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="DataViz",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern Teal & Coral Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap');
    
    /* Global Styles */
    .stApp {
        background: linear-gradient(180deg, #0a1628 0%, #1a2744 100%);
    }
    
    /* Main Header */
    .main-header {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(135deg, #0d9488 0%, #14b8a6 50%, #2dd4bf 100%);
        padding: 2.5rem 3rem;
        border-radius: 24px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(13, 148, 136, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    
    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        font-size: 1.2rem;
        opacity: 0.95;
        font-weight: 300;
    }
    
    /* Feature Cards */
    .feature-card {
        background: linear-gradient(145deg, #1e3a5f 0%, #0f2744 100%);
        border: 1px solid rgba(45, 212, 191, 0.3);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #0d9488, #f97316);
    }
    
    .feature-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 20px 50px rgba(13, 148, 136, 0.3);
        border-color: rgba(45, 212, 191, 0.6);
    }
    
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
        display: block;
    }
    
    .feature-title {
        font-family: 'Poppins', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: #2dd4bf;
        margin-bottom: 0.8rem;
    }
    
    .feature-desc {
        font-size: 0.95rem;
        color: #94a3b8;
        line-height: 1.6;
    }
    
    /* Insight Box */
    .insight-box {
        background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(251, 146, 60, 0.1) 100%);
        border-left: 4px solid #f97316;
        border-radius: 0 16px 16px 0;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        color: #fed7aa;
        font-size: 1rem;
        backdrop-filter: blur(10px);
    }
    
    .insight-box strong {
        color: #fb923c;
    }
    
    /* Visualization Card */
    .viz-card {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(45, 212, 191, 0.2);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    }
    
    .viz-card h4 {
        font-family: 'Poppins', sans-serif;
        color: #2dd4bf;
        font-size: 1.15rem;
        font-weight: 600;
        margin: 0;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(45, 212, 191, 0.2);
    }
    
    .viz-reason {
        background: rgba(13, 148, 136, 0.15);
        border-left: 3px solid #14b8a6;
        padding: 0.8rem 1rem;
        border-radius: 0 12px 12px 0;
        font-size: 0.9rem;
        color: #5eead4;
        margin: 1rem 0;
    }
    
    /* Stats Card */
    .stat-card {
        background: linear-gradient(145deg, #1e3a5f 0%, #0f2744 100%);
        border: 1px solid rgba(45, 212, 191, 0.3);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    
    .stat-value {
        font-family: 'Fira Code', monospace;
        font-size: 2.2rem;
        font-weight: 600;
        color: #2dd4bf;
        text-shadow: 0 0 20px rgba(45, 212, 191, 0.5);
    }
    
    .stat-label {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-top: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Metric Card */
    .metric-card {
        background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(45, 212, 191, 0.2);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .metric-value {
        font-family: 'Fira Code', monospace;
        font-size: 1.8rem;
        font-weight: 600;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    
    /* Reliability Badge */
    .reliability-badge {
        display: inline-block;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 0.5rem 0;
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.5);
        padding: 8px;
        border-radius: 16px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 500;
        color: #94a3b8;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0d9488, #14b8a6);
        color: white;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 1px solid rgba(45, 212, 191, 0.2);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #0d9488, #14b8a6);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(13, 148, 136, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(13, 148, 136, 0.5);
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>✨ DataViz</h1>
        <p>Transform your data into stunning visualizations and predictions with AI</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # API Key
        api_key = st.text_input(
            "🔑 Groq API Key", 
            type="password", 
            value=os.environ.get('GROQ_API_KEY', ''),
            help="Get free API key at https://console.groq.com/keys"
        )
        
        if not api_key:
            st.warning("Enter API key for AI analysis")
            st.markdown("[🔗 Get free API key](https://console.groq.com/keys)")
        else:
            st.success("✅ API key ready")
        
        st.markdown("---")
        
        # File Upload
        st.markdown("### 📁 Upload Data")
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file:
            st.success(f"✅ {uploaded_file.name}")
        
        st.markdown("---")
        st.markdown("**🚀 Powered by:**")
        st.markdown("• Groq LLM (Llama 3.1)")
        st.markdown("• Scikit-Learn")
        st.markdown("• Matplotlib & Seaborn")
    
    # Landing page when no file uploaded
    if uploaded_file is None:
        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <span class="feature-icon">🤖</span>
                <div class="feature-title">AI Analysis</div>
                <div class="feature-desc">LLM examines your data and selects best visualizations</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <span class="feature-icon">📊</span>
                <div class="feature-title">Visualizations</div>
                <div class="feature-desc">Auto-generates bar, line, scatter, heatmaps and more</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="feature-card">
                <span class="feature-icon">🎯</span>
                <div class="feature-title">Predictions</div>
                <div class="feature-desc">Train ML models and predict trends in your data</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown("""
            <div class="feature-card">
                <span class="feature-icon">📈</span>
                <div class="feature-title">Model Metrics</div>
                <div class="feature-desc">Evaluate reliability with R², RMSE, MAE and more</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.info("👈 **Upload a CSV file** in the sidebar to get started!")
        return
    
    # Load and preprocess data
    try:
        data = pd.read_csv(uploaded_file)
        
        # Parse date columns
        for col in data.columns:
            if 'date' in col.lower():
                try:
                    data[col] = pd.to_datetime(data[col], dayfirst=True)
                except:
                    pass
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return
    
    # Tabs - Added Predictions tab
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "📈 AI Visualizations", "🎯 Predictions", "💡 Insights"])
    
    # ==========================================================================
    # TAB 1: Data Overview
    # ==========================================================================
    with tab1:
        st.markdown("## 📊 Data Overview")
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Stats Cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{data.shape[0]:,}</div>
                <div class="stat-label">Total Rows</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{data.shape[1]}</div>
                <div class="stat-label">Columns</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{len(data.select_dtypes(include=[np.number]).columns)}</div>
                <div class="stat-label">Numeric</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            missing = data.isnull().sum().sum()
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{missing:,}</div>
                <div class="stat-label">Missing</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Data Preview
        st.markdown("### 📋 Data Preview")
        st.dataframe(data.head(100), use_container_width=True, height=400)
        
        # Column Details
        with st.expander("🔍 Column Details", expanded=False):
            col_info = []
            for col in data.columns:
                col_info.append({
                    'Column': col,
                    'Type': str(data[col].dtype),
                    'Non-Null': f"{data[col].notna().sum():,}",
                    'Null': f"{data[col].isnull().sum():,}",
                    'Unique': f"{data[col].nunique():,}"
                })
            st.dataframe(pd.DataFrame(col_info), use_container_width=True, hide_index=True)
        
        # Statistics
        with st.expander("📈 Numeric Statistics", expanded=False):
            st.dataframe(data.describe().round(2), use_container_width=True)
    
    # ==========================================================================
    # TAB 2: AI Visualizations
    # ==========================================================================
    with tab2:
        st.markdown("## 📈 AI-Generated Visualizations")
        st.markdown("<br>", unsafe_allow_html=True)
        
        if not api_key:
            st.warning("⚠️ Enter your Groq API key in the sidebar to enable AI-powered visualizations")
            st.markdown("[🔗 Get free API key →](https://console.groq.com/keys)")
        else:
            # Generate button
            if st.button("🚀 Generate AI Visualizations", type="primary", use_container_width=True):
                with st.spinner("🤖 AI is analyzing your data and creating visualizations..."):
                    profile = get_comprehensive_data_profile(data)
                    plan, error = get_llm_visualization_plan(profile, api_key)
                    
                    if plan is None:
                        st.error(f"❌ {error}")
                    else:
                        st.session_state['viz_plan'] = plan
                        st.session_state['data_for_viz'] = data
                        st.success("✅ AI analysis complete!")
            
            # Display visualizations
            if 'viz_plan' in st.session_state:
                plan = st.session_state['viz_plan']
                viz_data = st.session_state.get('data_for_viz', data)
                
                viz_configs = plan.get('recommended_visualizations', [])
                insights = plan.get('data_insights', [])
                
                if insights:
                    st.markdown("### 🔍 Key Insights")
                    for insight in insights:
                        st.markdown(f"""<div class="insight-box">💡 {insight}</div>""", unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                
                st.markdown(f"### 📊 {len(viz_configs)} Visualizations")
                
                for i in range(0, len(viz_configs), 2):
                    cols = st.columns(2)
                    for j, col in enumerate(cols):
                        if i + j < len(viz_configs):
                            config = viz_configs[i + j]
                            with col:
                                st.markdown(f"""<div class="viz-card"><h4>📊 {config.get('title', f'Chart {i+j+1}')}</h4></div>""", unsafe_allow_html=True)
                                if config.get('reason'):
                                    st.markdown(f"""<div class="viz-reason">📌 {config.get('reason')}</div>""", unsafe_allow_html=True)
                                try:
                                    fig = generate_dynamic_visualization(viz_data, config)
                                    st.pyplot(fig, use_container_width=True)
                                    plt.close(fig)
                                except Exception as e:
                                    st.error(f"Error: {e}")
            else:
                st.markdown("""<div style="text-align: center; padding: 3rem; color: #94a3b8;">
                    <p style="font-size: 3rem;">📊</p>
                    <p>Click the button above to generate visualizations</p>
                </div>""", unsafe_allow_html=True)
    
    # ==========================================================================
    # TAB 3: Predictions
    # ==========================================================================
    with tab3:
        st.markdown("## 🎯 ML Predictions & Trend Analysis")
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Get numeric columns for prediction
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            st.warning("⚠️ Need at least 2 numeric columns for prediction")
        else:
            # Target selection
            st.markdown("### 🎯 Select Target Variable")
            st.markdown("Choose which column you want to predict:")
            
            target_col = st.selectbox(
                "Target Variable",
                numeric_cols,
                help="This is the value you want to predict"
            )
            
            if target_col:
                # Show target stats
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-value" style="color: #0d9488;">{data[target_col].min():.2f}</div>
                        <div class="metric-label">Min</div>
                    </div>""", unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-value" style="color: #f97316;">{data[target_col].max():.2f}</div>
                        <div class="metric-label">Max</div>
                    </div>""", unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-value" style="color: #8b5cf6;">{data[target_col].mean():.2f}</div>
                        <div class="metric-label">Mean</div>
                    </div>""", unsafe_allow_html=True)
                with col4:
                    st.markdown(f"""<div class="metric-card">
                        <div class="metric-value" style="color: #ec4899;">{data[target_col].std():.2f}</div>
                        <div class="metric-label">Std Dev</div>
                    </div>""", unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Train button
                if st.button("🚀 Train Prediction Models", type="primary", use_container_width=True):
                    with st.spinner("🔄 Training 5 ML models... This may take a moment."):
                        try:
                            # Preprocess data
                            X, y, feature_names, prep_info = preprocess_for_prediction(data, target_col)
                            
                            # Train models
                            results = train_multiple_models(X, y)
                            
                            if results:
                                st.session_state['prediction_results'] = results
                                st.session_state['feature_names'] = feature_names
                                st.session_state['target_col'] = target_col
                                st.success(f"✅ Trained {len(results)} models successfully!")
                            else:
                                st.error("Failed to train models")
                        except Exception as e:
                            st.error(f"Error: {e}")
                
                # Display results
                if 'prediction_results' in st.session_state:
                    results = st.session_state['prediction_results']
                    feature_names = st.session_state['feature_names']
                    
                    st.markdown("---")
                    st.markdown("### 📊 Model Performance Comparison")
                    
                    # Best model info
                    best_name, best_result = get_best_model(results)
                    rating, rating_desc, rating_color = get_reliability_rating(best_result['metrics'])
                    
                    # Reliability banner
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, {rating_color}22, {rating_color}11); 
                                border: 2px solid {rating_color}; border-radius: 16px; padding: 1.5rem; margin: 1rem 0;">
                        <div style="display: flex; align-items: center; justify-content: space-between;">
                            <div>
                                <h3 style="color: {rating_color}; margin: 0;">🏆 Best Model: {best_name}</h3>
                                <p style="color: #94a3b8; margin: 0.5rem 0 0 0;">R² Score: {best_result['metrics']['r2']:.4f} | RMSE: {best_result['metrics']['rmse']:.2f}</p>
                            </div>
                            <div style="text-align: right;">
                                <span class="reliability-badge" style="background: {rating_color}; color: white;">
                                    {rating} Reliability
                                </span>
                                <p style="color: #94a3b8; margin: 0.5rem 0 0 0; font-size: 0.9rem;">{rating_desc}</p>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Model comparison chart
                    st.markdown("### 📈 Model Metrics Comparison")
                    fig = plot_model_comparison(results)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    
                    # Detailed metrics table
                    st.markdown("### 📋 Detailed Metrics")
                    metrics_data = []
                    for name, res in results.items():
                        m = res['metrics']
                        rating, _, _ = get_reliability_rating(m)
                        metrics_data.append({
                            'Model': name,
                            'R² Score': f"{m['r2']:.4f}",
                            'RMSE': f"{m['rmse']:.2f}",
                            'MAE': f"{m['mae']:.2f}",
                            'MAPE (%)': f"{m['mape']:.1f}" if not np.isnan(m['mape']) else 'N/A',
                            'CV Mean': f"{m['cv_mean']:.4f}",
                            'CV Std': f"±{m['cv_std']:.4f}",
                            'Reliability': rating
                        })
                    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
                    
                    # Metric explanations
                    with st.expander("📖 Understanding the Metrics", expanded=False):
                        st.markdown("""
                        **R² Score (Coefficient of Determination)**
                        - Range: 0 to 1 (can be negative for poor models)
                        - **> 0.9**: Excellent - Model explains 90%+ of variance
                        - **0.7-0.9**: Good - Reliable predictions
                        - **0.5-0.7**: Moderate - Use with caution
                        - **< 0.5**: Poor - Model may not be reliable
                        
                        **RMSE (Root Mean Squared Error)**
                        - Lower is better
                        - Same unit as target variable
                        - Penalizes large errors more
                        
                        **MAE (Mean Absolute Error)**
                        - Lower is better
                        - Average absolute difference between predicted and actual
                        - Less sensitive to outliers than RMSE
                        
                        **CV Mean & Std (Cross-Validation)**
                        - CV Mean: Average R² across 5 folds
                        - CV Std: Stability measure (lower = more stable)
                        - **Std < 0.05**: Very stable model
                        - **Std 0.05-0.1**: Moderately stable
                        - **Std > 0.1**: Unstable - predictions may vary
                        """)
                    
                    st.markdown("---")
                    
                    # Visualizations
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### 🎯 Actual vs Predicted")
                        fig = plot_actual_vs_predicted(
                            best_result['y_test'], 
                            best_result['y_pred'],
                            best_name,
                            best_result['metrics']
                        )
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    
                    with col2:
                        st.markdown("### 📊 Prediction Trend")
                        fig = plot_prediction_trend(
                            best_result['y_test'],
                            best_result['y_pred'],
                            best_name
                        )
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    
                    # Residuals
                    st.markdown("### 📉 Residual Analysis")
                    st.markdown("*Residuals show the difference between actual and predicted values. A good model has residuals centered around zero with no patterns.*")
                    fig = plot_residuals(best_result['y_test'], best_result['y_pred'], best_name)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    
                    # Feature Importance
                    if best_result['feature_importance'] is not None:
                        st.markdown("### 🔍 Feature Importance")
                        st.markdown("*Shows which features have the most impact on predictions.*")
                        fig = plot_feature_importance(
                            best_result['feature_importance'],
                            feature_names,
                            best_name
                        )
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
    
    # ==========================================================================
    # TAB 4: Insights
    # ==========================================================================
    with tab4:
        st.markdown("## 💡 AI Insights & Analysis")
        st.markdown("<br>", unsafe_allow_html=True)
        
        if not api_key:
            st.warning("⚠️ Enter your Groq API key to see AI insights")
        elif 'viz_plan' in st.session_state:
            plan = st.session_state['viz_plan']
            
            insights = plan.get('data_insights', [])
            if insights:
                st.markdown("### 🔍 Key Findings")
                for i, insight in enumerate(insights, 1):
                    st.markdown(f"""<div class="insight-box"><strong>Finding {i}:</strong> {insight}</div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown("### 📊 Visualization Summary")
            viz_configs = plan.get('recommended_visualizations', [])
            if viz_configs:
                viz_summary = []
                for config in viz_configs:
                    viz_summary.append({
                        'Type': config.get('type', 'N/A').upper(),
                        'Title': config.get('title', 'N/A'),
                        'X Column': config.get('x_column', 'N/A'),
                        'Y Column': config.get('y_column', 'N/A'),
                    })
                st.dataframe(pd.DataFrame(viz_summary), use_container_width=True, hide_index=True)
        else:
            st.info("👆 Generate visualizations first to see AI insights")
        
        # Prediction insights
        if 'prediction_results' in st.session_state:
            st.markdown("---")
            st.markdown("### 🎯 Prediction Model Summary")
            results = st.session_state['prediction_results']
            best_name, best_result = get_best_model(results)
            rating, rating_desc, _ = get_reliability_rating(best_result['metrics'])
            
            st.markdown(f"""
            **Best Performing Model:** {best_name}
            
            **Key Metrics:**
            - R² Score: {best_result['metrics']['r2']:.4f} ({rating} reliability)
            - RMSE: {best_result['metrics']['rmse']:.2f}
            - Cross-Validation Stability: ±{best_result['metrics']['cv_std']:.4f}
            
            **Interpretation:** {rating_desc}
            """)


if __name__ == "__main__":
    main()
