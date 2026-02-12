import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.model_performance = {}
        self.best_model = None
        self.best_model_name = None
        
    def define_models(self):
        """Define multiple ML models with optimized parameters"""
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                n_jobs=-1
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=-1
            ),
            'Logistic Regression': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            ),
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate='adaptive',
                max_iter=500,
                random_state=42
            )
        }
        return models
    
    def train_models(self, X_train, y_train):
        """Train all models"""
        print("Training models...")
        models = self.define_models()
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.models[name] = model
            print(f"✓ {name} trained successfully")
        
        print("All models trained successfully!")
        return self.models
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        }
        
        # Additional info
        metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred)
        metrics['classification_report'] = classification_report(y_test, y_pred)
        
        return metrics
    
    def evaluate_all_models(self, X_test, y_test):
        """Evaluate all trained models"""
        print("Evaluating models...")
        
        for name, model in self.models.items():
            print(f"Evaluating {name}...")
            metrics = self.evaluate_model(model, X_test, y_test, name)
            self.model_performance[name] = metrics
            
            print(f"✓ {name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
        
        # Find best model based on F1 score
        best_f1 = 0
        for name, metrics in self.model_performance.items():
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                self.best_model = self.models[name]
                self.best_model_name = name
        
        print(f"\nBest model: {self.best_model_name} (F1: {best_f1:.4f})")
        return self.model_performance
    
    def get_feature_importance(self, model_name, feature_names):
        """Get feature importance for tree-based models"""
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            return feature_importance
        elif hasattr(model, 'coef_'):
            # For linear models
            importance = np.abs(model.coef_[0])
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            return feature_importance
        
        return None
    
    def create_performance_comparison(self):
        """Create a comparison table of all models"""
        comparison_data = []
        
        for name, metrics in self.model_performance.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1 Score': metrics['f1_score'],
                'ROC AUC': metrics['roc_auc'] if metrics['roc_auc'] else 'N/A'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1 Score', ascending=False)
        return comparison_df
    
    def save_models(self, save_dir='models'):
        """Save all trained models"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for name, model in self.models.items():
            filename = f"{save_dir}/{name.lower().replace(' ', '_')}.pkl"
            joblib.dump(model, filename)
            print(f"✓ Saved {name} to {filename}")
        
        # Save best model separately
        if self.best_model:
            best_filename = f"{save_dir}/best_model.pkl"
            joblib.dump(self.best_model, best_filename)
            joblib.dump(self.best_model_name, f"{save_dir}/best_model_name.pkl")
            print(f"✓ Saved best model ({self.best_model_name}) to {best_filename}")
    
    def load_model(self, model_path):
        """Load a saved model"""
        return joblib.load(model_path)
    
    def predict_churn(self, model_name, data):
        """Make predictions using a specific model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        predictions = model.predict(data)
        probabilities = model.predict_proba(data)[:, 1] if hasattr(model, 'predict_proba') else None
        
        return {
            'predictions': predictions,
            'probabilities': probabilities
        }

if __name__ == "__main__":
    # Test the model training
    from preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('data/customer_churn.csv')
    processed_data = preprocessor.preprocess_data(df)
    
    # Train models
    trainer = ModelTrainer()
    trainer.train_models(processed_data['X_train'], processed_data['y_train'])
    
    # Evaluate models
    performance = trainer.evaluate_all_models(processed_data['X_test'], processed_data['y_test'])
    
    # Show performance comparison
    comparison = trainer.create_performance_comparison()
    print("\nModel Performance Comparison:")
    print(comparison.to_string(index=False))
    
    # Save models
    trainer.save_models()
