#!/usr/bin/env python3
"""
Main script to train and evaluate ML models for customer churn prediction
"""

import pandas as pd
import numpy as np
from preprocessing import DataPreprocessor
from models import ModelTrainer
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION - MODEL TRAINING")
    print("=" * 60)
    
    # Initialize components
    preprocessor = DataPreprocessor()
    trainer = ModelTrainer()
    
    # Load and preprocess data
    print("\n1. LOADING AND PREPROCESSING DATA")
    print("-" * 40)
    df = preprocessor.load_data('data/customer_churn.csv')
    processed_data = preprocessor.preprocess_data(df)
    
    # Train models
    print("\n2. TRAINING MODELS")
    print("-" * 40)
    trainer.train_models(processed_data['X_train'], processed_data['y_train'])
    
    # Evaluate models
    print("\n3. EVALUATING MODELS")
    print("-" * 40)
    performance = trainer.evaluate_all_models(processed_data['X_test'], processed_data['y_test'])
    
    # Display performance comparison
    comparison = trainer.create_performance_comparison()
    print("\nMODEL PERFORMANCE COMPARISON:")
    print("-" * 40)
    print(comparison.to_string(index=False, float_format='%.4f'))
    
    # Feature importance for best model
    print(f"\n4. FEATURE IMPORTANCE (Best Model: {trainer.best_model_name})")
    print("-" * 40)
    feature_importance = trainer.get_feature_importance(trainer.best_model_name, processed_data['feature_names'])
    if feature_importance is not None:
        print("Top 10 Important Features:")
        print(feature_importance.head(10).to_string(index=False))
    
    # Save models
    print("\n5. SAVING MODELS")
    print("-" * 40)
    trainer.save_models()
    
    # Save performance results
    comparison.to_csv('results/model_performance.csv', index=False)
    if feature_importance is not None:
        feature_importance.head(20).to_csv('results/feature_importance.csv', index=False)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"Best Model: {trainer.best_model_name}")
    print(f"Best F1 Score: {performance[trainer.best_model_name]['f1_score']:.4f}")
    print(f"Best Accuracy: {performance[trainer.best_model_name]['accuracy']:.4f}")
    print("\nFiles saved:")
    print("- Models: models/*.pkl")
    print("- Performance: results/model_performance.csv")
    print("- Feature Importance: results/feature_importance.csv")

if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    main()
