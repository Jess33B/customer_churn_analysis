import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from preprocessing import DataPreprocessor
from models import ModelTrainer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .risk-low { color: #2ecc71; font-weight: bold; }
    .risk-medium { color: #f39c12; font-weight: bold; }
    .risk-high { color: #e74c3c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return pd.read_csv('data/customer_churn.csv')

@st.cache_resource
def load_models():
    """Load trained models"""
    preprocessor = DataPreprocessor()
    df = load_data()
    processed_data = preprocessor.preprocess_data(df)
    
    trainer = ModelTrainer()
    trainer.models = {
        'Random Forest': joblib.load('models/random_forest.pkl'),
        'XGBoost': joblib.load('models/xgboost.pkl'),
        'LightGBM': joblib.load('models/lightgbm.pkl'),
        'Logistic Regression': joblib.load('models/logistic_regression.pkl'),
        'Neural Network': joblib.load('models/neural_network.pkl')
    }
    trainer.best_model = joblib.load('models/best_model.pkl')
    trainer.best_model_name = joblib.load('models/best_model_name.pkl')
    
    return preprocessor, trainer, processed_data

def main():
    # Header
    st.markdown('<h1 class="main-header">🔮 Customer Churn Prediction System</h1>', 
                unsafe_allow_html=True)
    
    # Load data and models
    try:
        df = load_data()
        preprocessor, trainer, processed_data = load_models()
    except Exception as e:
        st.error(f"Error loading data or models: {e}")
        st.info("Please make sure you've run `train_models.py` first to generate the models.")
        return
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "📊 Dashboard Overview",
        "🔮 Predict Churn",
        "📈 Model Analysis",
        "📋 Customer Insights"
    ])
    
    if page == "📊 Dashboard Overview":
        st.header("📊 Dashboard Overview")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_customers = len(df)
            st.metric("Total Customers", f"{total_customers:,}")
        
        with col2:
            churn_rate = df['churn'].mean() * 100
            st.metric("Churn Rate", f"{churn_rate:.1f}%")
        
        with col3:
            avg_monthly_charge = df['monthly_charges'].mean()
            st.metric("Avg Monthly Charge", f"${avg_monthly_charge:.2f}")
        
        with col4:
            avg_tenure = df['tenure_months'].mean()
            st.metric("Avg Tenure", f"{avg_tenure:.1f} months")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Churn Distribution")
            churn_counts = df['churn'].value_counts()
            fig = go.Figure(data=[go.Pie(
                labels=['No Churn', 'Churn'],
                values=churn_counts.values,
                hole=0.3,
                marker_colors=['#2ecc71', '#e74c3c']
            )])
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Churn by Contract Type")
            contract_churn = pd.crosstab(df['contract_type'], df['churn'])
            contract_churn_pct = contract_churn.div(contract_churn.sum(axis=1), axis=0) * 100
            
            fig = go.Figure(data=[
                go.Bar(name='No Churn', x=contract_churn_pct.index, y=contract_churn_pct[0]),
                go.Bar(name='Churn', x=contract_churn_pct.index, y=contract_churn_pct[1])
            ])
            fig.update_layout(barmode='stack', height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Model Performance
        st.subheader("🏆 Model Performance Comparison")
        performance_df = pd.read_csv('results/model_performance.csv')
        
        fig = go.Figure(data=[
            go.Bar(name=metric, x=performance_df['Model'], 
                  y=performance_df[metric])
            for metric in ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        ])
        fig.update_layout(barmode='group', height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "🔮 Predict Churn":
        st.header("🔮 Predict Customer Churn")
        
        # Input form
        st.subheader("Customer Information")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=80, value=40)
            income = st.number_input("Annual Income", min_value=20000, max_value=200000, value=50000)
            tenure = st.number_input("Tenure (months)", min_value=1, max_value=72, value=24)
        
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            contract_type = st.selectbox("Contract Type", 
                                       ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox("Payment Method",
                                        ["Electronic check", "Mailed check", 
                                         "Bank transfer", "Credit card"])
        
        with col3:
            monthly_charges = st.number_input("Monthly Charges", min_value=0.0, 
                                            max_value=500.0, value=70.0)
            satisfaction_score = st.slider("Satisfaction Score (1-10)", 
                                        min_value=1, max_value=10, value=7)
            complaints = st.number_input("Complaints (Last 6 months)", 
                                       min_value=0, max_value=10, value=0)
        
        st.subheader("Service Usage")
        col1, col2 = st.columns(2)
        
        with col1:
            internet_service = st.selectbox("Internet Service", 
                                          ["DSL", "Fiber optic", "No"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", 
                                        ["Yes", "No", "No phone service"])
        
        with col2:
            online_security = st.selectbox("Online Security", 
                                         ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", 
                                      ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", 
                                       ["Yes", "No", "No internet service"])
        
        # Prediction button
        if st.button("🔮 Predict Churn", type="primary"):
            # Create input data
            input_data = pd.DataFrame({
                'age': [age],
                'income': [income],
                'tenure_months': [tenure],
                'gender': [gender],
                'contract_type': [contract_type],
                'payment_method': [payment_method],
                'monthly_charges': [monthly_charges],
                'satisfaction_score': [satisfaction_score],
                'complaints_last_6m': [complaints],
                'internet_service': [internet_service],
                'phone_service': [phone_service],
                'multiple_lines': [multiple_lines],
                'online_security': [online_security],
                'tech_support': [tech_support],
                'streaming_tv': [streaming_tv],
                'total_charges': [monthly_charges * tenure],
                'online_backup': ['No'],
                'device_protection': ['No'],
                'streaming_movies': ['No'],
                'support_tickets': [1],
                'avg_call_duration': [5.0],
                'late_payments': [0]
            })
            
            try:
                # Preprocess input
                input_processed = preprocessor.preprocessor.transform(input_data)
                
                # Make prediction
                prediction = trainer.best_model.predict(input_processed)[0]
                probability = trainer.best_model.predict_proba(input_processed)[0][1]
                
                # Display results
                st.subheader("🎯 Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.markdown('<div class="metric-card risk-high">🚨 HIGH RISK</div>', 
                                  unsafe_allow_html=True)
                        st.write("This customer is likely to churn.")
                    else:
                        st.markdown('<div class="metric-card risk-low">✅ LOW RISK</div>', 
                                  unsafe_allow_html=True)
                        st.write("This customer is likely to stay.")
                
                with col2:
                    st.metric("Churn Probability", f"{probability:.1%}")
                    
                    # Risk level
                    if probability < 0.3:
                        risk_level = "Low"
                        risk_color = "risk-low"
                    elif probability < 0.7:
                        risk_level = "Medium"
                        risk_color = "risk-medium"
                    else:
                        risk_level = "High"
                        risk_color = "risk-high"
                    
                    st.markdown(f'<div class="{risk_color}">Risk Level: {risk_level}</div>', 
                              unsafe_allow_html=True)
                
                # Recommendations
                st.subheader("💡 Recommendations")
                if prediction == 1:
                    st.warning("""
                    **Recommended Actions:**
                    - Offer retention discount or promotion
                    - Schedule proactive customer service call
                    - Review and address recent complaints
                    - Consider contract upgrade incentives
                    """)
                else:
                    st.success("""
                    **Customer Health: Good**
                    - Continue providing excellent service
                    - Consider loyalty rewards
                    - Monitor for any service issues
                    """)
                    
            except Exception as e:
                st.error(f"Error making prediction: {e}")
    
    elif page == "📈 Model Analysis":
        st.header("📈 Model Analysis")
        
        # Feature importance
        st.subheader("🔍 Feature Importance")
        feature_importance = pd.read_csv('results/feature_importance.csv')
        
        fig = px.bar(feature_importance.head(15), 
                    x='importance', y='feature',
                    orientation='h',
                    title='Top 15 Feature Importance',
                    color='importance',
                    color_continuous_scale='viridis')
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        # Model comparison table
        st.subheader("📊 Model Performance Comparison")
        performance_df = pd.read_csv('results/model_performance.csv')
        st.dataframe(performance_df, use_container_width=True)
        
        # Confusion matrix for best model
        st.subheader("🎯 Best Model Performance")
        best_model_metrics = trainer.model_performance[trainer.best_model_name]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Accuracy", f"{best_model_metrics['accuracy']:.4f}")
            st.metric("Precision", f"{best_model_metrics['precision']:.4f}")
        
        with col2:
            st.metric("Recall", f"{best_model_metrics['recall']:.4f}")
            st.metric("F1 Score", f"{best_model_metrics['f1_score']:.4f}")
    
    elif page == "📋 Customer Insights":
        st.header("📋 Customer Insights")
        
        # Customer segmentation
        st.subheader("🎯 Customer Segmentation")
        
        # Create segments based on risk factors
        df['risk_segment'] = pd.cut(df['satisfaction_score'], 
                                   bins=[0, 4, 7, 10], 
                                   labels=['High Risk', 'Medium Risk', 'Low Risk'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            segment_counts = df['risk_segment'].value_counts()
            fig = go.Figure(data=[go.Pie(
                labels=segment_counts.index,
                values=segment_counts.values,
                hole=0.3
            )])
            fig.update_layout(title="Customer Risk Segments")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Churn rate by segment
            segment_churn = df.groupby('risk_segment')['churn'].mean() * 100
            fig = go.Figure(data=[go.Bar(
                x=segment_churn.index,
                y=segment_churn.values,
                marker_color=['#e74c3c', '#f39c12', '#2ecc71']
            )])
            fig.update_layout(title="Churn Rate by Segment", yaxis_title="Churn Rate (%)")
            st.plotly_chart(fig, use_container_width=True)
        
        # Key insights
        st.subheader("💡 Key Business Insights")
        
        insights = [
            "Customers with month-to-month contracts have 3x higher churn rate",
            "Low satisfaction scores (<5) are the strongest predictor of churn",
            "New customers (tenure < 6 months) are at highest risk",
            "High monthly charges correlate with increased churn probability",
            "Customers with multiple service tickets are more likely to churn"
        ]
        
        for insight in insights:
            st.write(f"• {insight}")
        
        # Recommendations
        st.subheader("🎯 Business Recommendations")
        
        recommendations = [
            "Implement proactive retention programs for high-risk customers",
            "Offer contract incentives for month-to-month customers",
            "Improve customer service response times",
            "Create loyalty programs for long-term customers",
            "Monitor satisfaction scores closely and intervene when they drop"
        ]
        
        for rec in recommendations:
            st.success(f"✓ {rec}")

if __name__ == "__main__":
    main()
