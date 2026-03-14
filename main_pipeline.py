#!/usr/bin/env python3
"""
Customer Churn Prediction - Complete ML Pipeline
================================================

This script runs the complete machine learning pipeline from data preprocessing
to model deployment and evaluation.

Usage:
    python main_pipeline.py --data <dataset_path> [--mode <train|predict|evaluate>]

Example:
    python main_pipeline.py --data customer_churn.csv --mode train
"""

import argparse
import os
import sys
from datetime import datetime
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Import project modules
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator
from prediction_engine import PredictionEngine

class ChurnPredictionPipeline:
    """Complete ML pipeline for customer churn prediction"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.prediction_engine = None
        
    def run_training_pipeline(self, data_path):
        """Run complete training pipeline"""
        print("="*80)
        print("CUSTOMER CHURN PREDICTION - TRAINING PIPELINE")
        print("="*80)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Dataset: {data_path}")
        
        try:
            # Step 1: Data Preprocessing
            print("\n🔧 STEP 1: DATA PREPROCESSING")
            print("-" * 50)
            
            X_train, X_test, y_train, y_test = self.preprocessor.preprocess_pipeline(
                data_path, create_visualizations=True
            )
            
            if X_train is None:
                raise ValueError("Data preprocessing failed")
            
            # Step 2: Model Training
            print("\n🤖 STEP 2: MODEL TRAINING")
            print("-" * 50)
            
            self.trainer.initialize_models()
            training_results = self.trainer.train_models(X_train, y_train, cv_folds=5)
            
            # Step 3: Hyperparameter Tuning
            print("\n⚡ STEP 3: HYPERPARAMETER TUNING")
            print("-" * 50)
            
            best_model_name = self.trainer.best_model_name
            if best_model_name:
                # Extract base model name (remove " (Tuned)" suffix if present)
                base_model_name = best_model_name.replace(' (Tuned)', '')
                self.trainer.hyperparameter_tuning(
                    X_train, y_train, base_model_name, tuning_method='random'
                )
            
            # Step 4: Model Evaluation
            print("\n📊 STEP 4: MODEL EVALUATION")
            print("-" * 50)
            
            evaluation_metrics = self.evaluator.comprehensive_evaluation(
                self.trainer.best_model, X_test, y_test, self.trainer.best_model_name
            )
            
            # Step 5: Feature Importance Analysis
            print("\n🎯 STEP 5: FEATURE IMPORTANCE")
            print("-" * 50)
            
            feature_names = X_train.columns.tolist()
            feature_importance_df = self.trainer.plot_feature_importance(feature_names)
            
            # Step 6: Business Impact Analysis
            print("\n💰 STEP 6: BUSINESS IMPACT ANALYSIS")
            print("-" * 50)
            
            business_impact = self.evaluator.business_impact_analysis(
                self.trainer.best_model_name
            )
            
            # Step 7: Save Model and Artifacts
            print("\n💾 STEP 7: SAVE MODEL AND ARTIFACTS")
            print("-" * 50)
            
            model_path = self.trainer.save_model('best_churn_model.pkl')
            
            # Save feature importance
            if feature_importance_df is not None:
                feature_importance_df.to_csv('feature_importance.csv', index=False)
                print("Feature importance saved as 'feature_importance.csv'")
            
            # Save evaluation report
            self.evaluator.generate_evaluation_report(
                [self.trainer.best_model_name], 
                'model_evaluation_report.txt'
            )
            
            # Step 8: Create Visualizations Dashboard
            print("\n📈 STEP 8: CREATE VISUALIZATION DASHBOARD")
            print("-" * 50)
            
            self.evaluator.create_visualization_dashboard([self.trainer.best_model_name])
            
            # Print final summary
            self.print_training_summary(evaluation_metrics, business_impact)
            
            print(f"\n✅ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            return True
            
        except Exception as e:
            print(f"\n❌ TRAINING PIPELINE FAILED: {str(e)}")
            return False
    
    def run_prediction_mode(self, model_path, customer_data=None):
        """Run prediction mode"""
        print("="*80)
        print("CUSTOMER CHURN PREDICTION - PREDICTION MODE")
        print("="*80)
        
        try:
            # Initialize prediction engine
            self.prediction_engine = PredictionEngine(model_path)
            
            if customer_data:
                # Single prediction
                if isinstance(customer_data, dict):
                    result = self.prediction_engine.predict_single(customer_data)
                    self.print_prediction_result(result)
                
                # Batch prediction
                elif isinstance(customer_data, list):
                    results = self.prediction_engine.predict_batch(customer_data)
                    for i, result in enumerate(results):
                        print(f"\n--- Customer {i+1} ---")
                        self.print_prediction_result(result)
            
            else:
                # Interactive prediction mode
                self.interactive_prediction()
            
            return True
            
        except Exception as e:
            print(f"❌ PREDICTION FAILED: {str(e)}")
            return False
    
    def interactive_prediction(self):
        """Interactive prediction mode"""
        print("\n🔮 INTERACTIVE PREDICTION MODE")
        print("-" * 50)
        print("Enter customer data for churn prediction")
        print("Type 'quit' to exit\n")
        
        while True:
            try:
                print("Enter customer information:")
                customer_data = {}
                
                # Required fields
                customer_data['customerID'] = input("Customer ID: ").strip()
                if customer_data['customerID'].lower() == 'quit':
                    break
                
                customer_data['tenure'] = int(input("Tenure (months): "))
                customer_data['MonthlyCharges'] = float(input("Monthly Charges: "))
                customer_data['Contract'] = input("Contract (Month-to-month/One year/Two year): ").strip()
                customer_data['InternetService'] = input("Internet Service (DSL/Fiber optic/No): ").strip()
                customer_data['PaymentMethod'] = input("Payment Method: ").strip()
                
                # Optional fields with defaults
                customer_data['gender'] = input("Gender (Male/Female) [Male]: ").strip() or 'Male'
                customer_data['SeniorCitizen'] = int(input("Senior Citizen (0/1) [0]: ") or '0')
                customer_data['Partner'] = input("Partner (Yes/No) [No]: ").strip() or 'No'
                customer_data['Dependents'] = input("Dependents (Yes/No) [No]: ").strip() or 'No'
                
                # Make prediction
                result = self.prediction_engine.predict_single(customer_data)
                self.print_prediction_result(result)
                
                print("\n" + "="*50 + "\n")
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {str(e)}")
                continue
    
    def print_prediction_result(self, result):
        """Print prediction result in formatted way"""
        if result['status'] == 'success':
            print(f"\n📊 PREDICTION RESULT")
            print("-" * 30)
            print(f"Customer ID: {result['customer_id']}")
            print(f"Churn Probability: {result['churn_probability']:.3f}")
            print(f"Churn Prediction: {'🔴 YES' if result['churn_prediction'] == 1 else '🟢 NO'}")
            print(f"Risk Category: {result['risk_category'].upper()}")
            
            strategy = result['retention_strategy']
            print(f"\n💡 RETENTION STRATEGY:")
            print(f"  Discount: {strategy.get('discount_percentage', 0)}%")
            print(f"  Free Months: {strategy.get('free_months', 0)}")
            print(f"  Priority Support: {'Yes' if strategy.get('priority_support') else 'No'}")
        else:
            print(f"❌ Prediction failed: {result['error']}")
    
    def print_training_summary(self, metrics, business_impact):
        """Print comprehensive training summary"""
        print("\n" + "="*80)
        print("📋 TRAINING PIPELINE SUMMARY")
        print("="*80)
        
        print(f"\n🏆 BEST MODEL: {self.trainer.best_model_name}")
        print(f"📈 MODEL PERFORMANCE:")
        print(f"   Accuracy:     {metrics['accuracy']:.4f}")
        print(f"   Precision:    {metrics['precision']:.4f}")
        print(f"   Recall:       {metrics['recall']:.4f}")
        print(f"   F1-Score:     {metrics['f1_score']:.4f}")
        print(f"   ROC-AUC:      {metrics['roc_auc']:.4f}")
        
        if business_impact:
            print(f"\n💰 BUSINESS IMPACT:")
            print(f"   Revenue Saved:     ${business_impact.get('revenue_saved', 0):,.0f}")
            print(f"   Retention Cost:    ${business_impact.get('retention_cost', 0):,.0f}")
            print(f"   Net Impact:        ${business_impact.get('net_impact', 0):,.0f}")
            print(f"   ROI:               {business_impact.get('roi', 0):.1f}%")
        
        print(f"\n📁 OUTPUT FILES CREATED:")
        print(f"   - best_churn_model.pkl (Trained model)")
        print(f"   - feature_importance.csv (Feature rankings)")
        print(f"   - model_evaluation_report.txt (Detailed metrics)")
        print(f"   - model_evaluation_dashboard.html (Interactive dashboard)")
        print(f"   - Various visualization PNG files")
    
    def run_evaluation_mode(self, model_path, test_data_path):
        """Run evaluation mode with existing model"""
        print("="*80)
        print("CUSTOMER CHURN PREDICTION - EVALUATION MODE")
        print("="*80)
        
        try:
            # Load and preprocess test data
            X_train, X_test, y_train, y_test = self.preprocessor.preprocess_pipeline(
                test_data_path, create_visualizations=False
            )
            
            # Load model
            self.trainer.load_model(model_path)
            
            # Evaluate model
            evaluation_metrics = self.evaluator.comprehensive_evaluation(
                self.trainer.best_model, X_test, y_test, self.trainer.best_model_name
            )
            
            # Business impact analysis
            business_impact = self.evaluator.business_impact_analysis(
                self.trainer.best_model_name
            )
            
            # Generate comprehensive report
            self.evaluator.create_visualization_dashboard([self.trainer.best_model_name])
            self.evaluator.generate_evaluation_report(
                [self.trainer.best_model_name], 
                'evaluation_report.txt'
            )
            
            self.print_training_summary(evaluation_metrics, business_impact)
            
            print(f"\n✅ EVALUATION COMPLETED SUCCESSFULLY!")
            
            return True
            
        except Exception as e:
            print(f"❌ EVALUATION FAILED: {str(e)}")
            return False

def main():
    """Main function to run the pipeline"""
    parser = argparse.ArgumentParser(description='Customer Churn Prediction ML Pipeline')
    parser.add_argument('--data', type=str, help='Path to the dataset CSV file')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'evaluate'], 
                       default='train', help='Pipeline mode')
    parser.add_argument('--model', type=str, default='best_churn_model.pkl', 
                       help='Path to saved model file')
    parser.add_argument('--customer', type=str, help='JSON string with customer data')
    
    args = parser.parse_args()
    
    pipeline = ChurnPredictionPipeline()
    
    if args.mode == 'train':
        if not args.data:
            print("Error: --data path required for training mode")
            sys.exit(1)
        
        success = pipeline.run_training_pipeline(args.data)
        sys.exit(0 if success else 1)
    
    elif args.mode == 'predict':
        customer_data = None
        if args.customer:
            import json
            try:
                customer_data = json.loads(args.customer)
            except json.JSONDecodeError:
                print("Error: Invalid JSON format for customer data")
                sys.exit(1)
        
        success = pipeline.run_prediction_mode(args.model, customer_data)
        sys.exit(0 if success else 1)
    
    elif args.mode == 'evaluate':
        if not args.data:
            print("Error: --data path required for evaluation mode")
            sys.exit(1)
        
        success = pipeline.run_evaluation_mode(args.model, args.data)
        sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
