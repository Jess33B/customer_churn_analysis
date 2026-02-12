import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_customer_data(n_customers=10000):
    """Generate realistic customer churn dataset"""
    
    np.random.seed(42)
    
    # Customer demographics
    data = {
        'customer_id': range(1, n_customers + 1),
        'age': np.random.normal(40, 12, n_customers).astype(int),
        'gender': np.random.choice(['Male', 'Female'], n_customers),
        'income': np.random.lognormal(10, 0.5, n_customers).astype(int),
        'tenure_months': np.random.exponential(24, n_customers).astype(int),
        'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_customers, p=[0.5, 0.3, 0.2]),
        'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_customers),
        
        # Service usage
        'monthly_charges': np.random.gamma(2, 30, n_customers),
        'total_charges': np.zeros(n_customers),
        'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_customers, p=[0.3, 0.5, 0.2]),
        'phone_service': np.random.choice(['Yes', 'No'], n_customers, p=[0.9, 0.1]),
        'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_customers, p=[0.4, 0.5, 0.1]),
        'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.3, 0.5, 0.2]),
        'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.35, 0.45, 0.2]),
        'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.3, 0.5, 0.2]),
        'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.25, 0.55, 0.2]),
        'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.4, 0.4, 0.2]),
        'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_customers, p=[0.4, 0.4, 0.2]),
        
        # Customer satisfaction metrics
        'satisfaction_score': np.random.normal(7, 2, n_customers).clip(1, 10),
        'complaints_last_6m': np.random.poisson(0.5, n_customers),
        'support_tickets': np.random.poisson(1.2, n_customers),
        'avg_call_duration': np.random.exponential(5, n_customers),
        'late_payments': np.random.poisson(0.3, n_customers),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate total charges
    df['total_charges'] = df['monthly_charges'] * df['tenure_months']
    
    # Generate churn based on multiple factors
    churn_prob = (
        0.1 +  # base probability
        (df['tenure_months'] < 6) * 0.3 +  # new customers
        (df['contract_type'] == 'Month-to-month') * 0.2 +  # month-to-month contracts
        (df['complaints_last_6m'] > 2) * 0.25 +  # high complaints
        (df['satisfaction_score'] < 5) * 0.3 +  # low satisfaction
        (df['late_payments'] > 1) * 0.2 +  # payment issues
        (df['support_tickets'] > 3) * 0.15 +  # high support usage
        (df['monthly_charges'] > 100) * 0.1  # high cost
    )
    
    # Add some randomness
    churn_prob = np.clip(churn_prob + np.random.normal(0, 0.1, n_customers), 0, 1)
    df['churn'] = (churn_prob > np.random.random(n_customers)).astype(int)
    
    # Add some noise to make it more realistic
    df['age'] = np.clip(df['age'], 18, 80)
    df['income'] = np.clip(df['income'], 20000, 200000)
    df['tenure_months'] = np.clip(df['tenure_months'], 1, 72)
    
    return df

if __name__ == "__main__":
    # Generate and save dataset
    df = generate_customer_data(10000)
    df.to_csv('data/customer_churn.csv', index=False)
    print(f"Generated dataset with {len(df)} customers")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print("\nDataset saved to data/customer_churn.csv")
