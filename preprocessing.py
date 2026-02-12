import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.preprocessor = None
        self.feature_columns = None
        
    def load_data(self, filepath):
        """Load and validate data"""
        df = pd.read_csv(filepath)
        print(f"Dataset shape: {df.shape}")
        print(f"Churn rate: {df['churn'].mean():.2%}")
        return df
    
    def create_features(self, df):
        """Create engineered features"""
        df = df.copy()
        
        # Ratio features
        df['charges_to_income_ratio'] = df['monthly_charges'] / (df['income'] / 12)
        df['complaints_per_month'] = df['complaints_last_6m'] / 6
        df['support_tickets_per_month'] = df['support_tickets'] / df['tenure_months'].clip(lower=1)
        
        # Interaction features
        df['high_cost_low_satisfaction'] = ((df['monthly_charges'] > df['monthly_charges'].median()) & 
                                           (df['satisfaction_score'] < 5)).astype(int)
        
        # Tenure categories
        df['tenure_category'] = pd.cut(df['tenure_months'], 
                                     bins=[0, 6, 12, 24, 48, 100], 
                                     labels=['New', 'Recent', 'Established', 'Loyal', 'Very Loyal'])
        
        # Service complexity score
        service_cols = ['phone_service', 'multiple_lines', 'online_security', 'online_backup', 
                       'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies']
        df['service_complexity'] = df[service_cols].apply(lambda x: (x == 'Yes').sum(), axis=1)
        
        # Risk score based on multiple factors
        df['risk_score'] = (
            (df['complaints_last_6m'] * 0.3) +
            (df['late_payments'] * 0.2) +
            ((10 - df['satisfaction_score']) * 0.2) +
            (df['support_tickets'] * 0.1) +
            ((df['contract_type'] == 'Month-to-month') * 0.2)
        )
        
        return df
    
    def identify_column_types(self, df):
        """Identify categorical and numerical columns"""
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Remove target and ID columns
        if 'churn' in numerical_cols:
            numerical_cols.remove('churn')
        if 'customer_id' in numerical_cols:
            numerical_cols.remove('customer_id')
            
        return categorical_cols, numerical_cols
    
    def create_preprocessor(self, categorical_cols, numerical_cols):
        """Create preprocessing pipeline"""
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_cols),
                ('cat', categorical_transformer, categorical_cols)
            ])
        
        return self.preprocessor
    
    def preprocess_data(self, df, test_size=0.2, random_state=42):
        """Complete preprocessing pipeline"""
        print("Starting data preprocessing...")
        
        # Create engineered features
        df = self.create_features(df)
        print("✓ Feature engineering completed")
        
        # Identify column types
        categorical_cols, numerical_cols = self.identify_column_types(df)
        print(f"✓ Identified {len(categorical_cols)} categorical and {len(numerical_cols)} numerical columns")
        
        # Prepare features and target
        X = df.drop(['churn', 'customer_id'], axis=1, errors='ignore')
        y = df['churn']
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Create preprocessor
        preprocessor = self.create_preprocessor(categorical_cols, numerical_cols)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Fit preprocessor and transform data
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Get feature names after preprocessing
        feature_names = (numerical_cols + 
                        list(preprocessor.named_transformers_['cat']
                            .named_steps['onehot']
                            .get_feature_names_out(categorical_cols)))
        
        print(f"✓ Data preprocessing completed")
        print(f"Training set shape: {X_train_processed.shape}")
        print(f"Test set shape: {X_test_processed.shape}")
        print(f"Feature count after preprocessing: {len(feature_names)}")
        
        return {
            'X_train': X_train_processed,
            'X_test': X_test_processed,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': feature_names,
            'preprocessor': preprocessor,
            'original_X_train': X_train,
            'original_X_test': X_test
        }
    
    def get_feature_importance_data(self, preprocessed_data):
        """Prepare data for feature importance analysis"""
        return {
            'feature_names': preprocessed_data['feature_names'],
            'X_train': preprocessed_data['X_train'],
            'y_train': preprocessed_data['y_train'],
            'original_features': preprocessed_data['original_X_train'].columns.tolist()
        }

if __name__ == "__main__":
    # Test the preprocessing pipeline
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('data/customer_churn.csv')
    processed_data = preprocessor.preprocess_data(df)
    
    print("\nPreprocessing completed successfully!")
    print(f"Training data shape: {processed_data['X_train'].shape}")
    print(f"Test data shape: {processed_data['X_test'].shape}")
