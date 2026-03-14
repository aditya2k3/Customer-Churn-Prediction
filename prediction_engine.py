import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
import logging
from typing import Dict, List, Union, Optional
import warnings
warnings.filterwarnings('ignore')

class PredictionEngine:
    """
    Production-ready prediction engine for customer churn prediction
    """
    
    def __init__(self, model_path='best_churn_model.pkl', config_path='prediction_config.json'):
        self.model = None
        self.model_name = None
        self.feature_columns = None
        self.scaler = None
        self.label_encoders = {}
        self.config = {}
        self.prediction_history = []
        
        # Load model and configuration
        self.load_model(model_path)
        self.load_config(config_path)
        
        # Setup logging
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('prediction_engine.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_model(self, model_path):
        """Load trained model and preprocessing components"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.model_name = model_data['model_name']
            self.feature_columns = model_data.get('feature_columns', None)
            
            # Load preprocessing components if available
            if 'scaler' in model_data:
                self.scaler = model_data['scaler']
            if 'label_encoders' in model_data:
                self.label_encoders = model_data['label_encoders']
                
            self.logger.info(f"Model loaded successfully: {self.model_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            return False
    
    def load_config(self, config_path):
        """Load prediction configuration"""
        try:
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            self.logger.info("Configuration loaded successfully")
        except FileNotFoundError:
            # Create default configuration
            self.config = self.create_default_config()
            self.save_config(config_path)
            self.logger.info("Default configuration created")
        except Exception as e:
            self.logger.error(f"Error loading config: {str(e)}")
            self.config = self.create_default_config()
    
    def create_default_config(self):
        """Create default prediction configuration"""
        return {
            "prediction_threshold": 0.5,
            "high_risk_threshold": 0.7,
            "medium_risk_threshold": 0.4,
            "feature_validation": True,
            "log_predictions": True,
            "business_rules": {
                "min_tenure_months": 1,
                "max_monthly_charges": 1000,
                "required_fields": ["tenure", "MonthlyCharges", "Contract"]
            },
            "retention_strategies": {
                "high_risk": {
                    "discount_percentage": 25,
                    "free_months": 2,
                    "priority_support": True
                },
                "medium_risk": {
                    "discount_percentage": 15,
                    "free_months": 1,
                    "priority_support": False
                },
                "low_risk": {
                    "discount_percentage": 5,
                    "free_months": 0,
                    "priority_support": False
                }
            }
        }
    
    def save_config(self, config_path='prediction_config.json'):
        """Save current configuration"""
        try:
            with open(config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            self.logger.info("Configuration saved successfully")
        except Exception as e:
            self.logger.error(f"Error saving config: {str(e)}")
    
    def validate_input_data(self, data: Union[Dict, pd.DataFrame]) -> bool:
        """Validate input data against business rules"""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Check required fields
        required_fields = self.config['business_rules']['required_fields']
        missing_fields = [field for field in required_fields if field not in df.columns]
        
        if missing_fields:
            self.logger.error(f"Missing required fields: {missing_fields}")
            return False
        
        # Validate business rules
        try:
            if 'tenure' in df.columns:
                if (df['tenure'] < self.config['business_rules']['min_tenure_months']).any():
                    self.logger.warning("Some customers have tenure below minimum threshold")
            
            if 'MonthlyCharges' in df.columns:
                if (df['MonthlyCharges'] > self.config['business_rules']['max_monthly_charges']).any():
                    self.logger.warning("Some customers have unusually high monthly charges")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Validation error: {str(e)}")
            return False
    
    def preprocess_input(self, data: Union[Dict, pd.DataFrame]) -> pd.DataFrame:
        """Preprocess input data for prediction"""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Handle missing values
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        # Fill missing numeric values with median
        for col in numeric_columns:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
        
        # Fill missing categorical values with mode
        for col in categorical_columns:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                df[col].fillna(mode_val, inplace=True)
        
        # Encode categorical variables
        for col in categorical_columns:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                # Handle unseen categories
                unique_values = set(df[col].unique())
                known_values = set(le.classes_)
                unknown_values = unique_values - known_values
                
                if unknown_values:
                    self.logger.warning(f"Unknown categories in {col}: {unknown_values}")
                    # Map unknown values to most common class
                    df[col] = df[col].apply(lambda x: x if x in known_values else le.classes_[0])
                
                df[col] = le.transform(df[col])
        
        # Ensure all expected features are present
        if self.feature_columns is not None:
            missing_features = set(self.feature_columns) - set(df.columns)
            for feature in missing_features:
                df[feature] = 0  # Add missing features with default value
            
            # Reorder columns to match training data
            df = df[self.feature_columns]
        
        # Scale features if scaler is available
        if self.scaler is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = self.scaler.transform(df[numeric_cols])
        
        return df
    
    def predict_single(self, customer_data: Dict) -> Dict:
        """Make prediction for a single customer"""
        try:
            # Validate input
            if self.config['feature_validation']:
                if not self.validate_input_data(customer_data):
                    return {
                        'error': 'Input validation failed',
                        'status': 'error'
                    }
            
            # Preprocess data
            processed_data = self.preprocess_input(customer_data)
            
            # Make prediction
            churn_probability = self.model.predict_proba(processed_data)[0, 1]
            churn_prediction = int(churn_probability >= self.config['prediction_threshold'])
            
            # Determine risk category
            if churn_probability >= self.config['high_risk_threshold']:
                risk_category = 'high'
            elif churn_probability >= self.config['medium_risk_threshold']:
                risk_category = 'medium'
            else:
                risk_category = 'low'
            
            # Get retention strategy
            retention_strategy = self.config['retention_strategies'][f'{risk_category}_risk']
            
            # Create result
            result = {
                'customer_id': customer_data.get('customerID', 'Unknown'),
                'churn_probability': float(churn_probability),
                'churn_prediction': churn_prediction,
                'risk_category': risk_category,
                'retention_strategy': retention_strategy,
                'prediction_timestamp': datetime.now().isoformat(),
                'model_name': self.model_name,
                'status': 'success'
            }
            
            # Log prediction if enabled
            if self.config['log_predictions']:
                self.log_prediction(result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Prediction error: {str(e)}")
            return {
                'error': str(e),
                'status': 'error'
            }
    
    def predict_batch(self, customer_data_list: List[Dict]) -> List[Dict]:
        """Make predictions for multiple customers"""
        results = []
        
        try:
            # Convert to DataFrame for batch processing
            df = pd.DataFrame(customer_data_list)
            
            # Validate input
            if self.config['feature_validation']:
                if not self.validate_input_data(df):
                    return [{'error': 'Input validation failed', 'status': 'error'} for _ in customer_data_list]
            
            # Preprocess data
            processed_data = self.preprocess_input(df)
            
            # Make predictions
            churn_probabilities = self.model.predict_proba(processed_data)[:, 1]
            churn_predictions = (churn_probabilities >= self.config['prediction_threshold']).astype(int)
            
            # Process each result
            for i, customer_data in enumerate(customer_data_list):
                churn_prob = churn_probabilities[i]
                churn_pred = churn_predictions[i]
                
                # Determine risk category
                if churn_prob >= self.config['high_risk_threshold']:
                    risk_category = 'high'
                elif churn_prob >= self.config['medium_risk_threshold']:
                    risk_category = 'medium'
                else:
                    risk_category = 'low'
                
                # Get retention strategy
                retention_strategy = self.config['retention_strategies'][f'{risk_category}_risk']
                
                result = {
                    'customer_id': customer_data.get('customerID', f'Customer_{i+1}'),
                    'churn_probability': float(churn_prob),
                    'churn_prediction': int(churn_pred),
                    'risk_category': risk_category,
                    'retention_strategy': retention_strategy,
                    'prediction_timestamp': datetime.now().isoformat(),
                    'model_name': self.model_name,
                    'status': 'success'
                }
                
                results.append(result)
                
                # Log prediction if enabled
                if self.config['log_predictions']:
                    self.log_prediction(result)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Batch prediction error: {str(e)}")
            return [{'error': str(e), 'status': 'error'} for _ in customer_data_list]
    
    def log_prediction(self, prediction_result: Dict):
        """Log prediction results"""
        try:
            self.prediction_history.append(prediction_result)
            
            # Keep only last 1000 predictions in memory
            if len(self.prediction_history) > 1000:
                self.prediction_history = self.prediction_history[-1000:]
            
            self.logger.info(f"Prediction logged for customer {prediction_result['customer_id']}: "
                           f"Risk={prediction_result['risk_category']}, "
                           f"Probability={prediction_result['churn_probability']:.3f}")
            
        except Exception as e:
            self.logger.error(f"Logging error: {str(e)}")
    
    def get_prediction_statistics(self, days: int = 30) -> Dict:
        """Get prediction statistics for the last N days"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days)
            
            # Filter predictions within the specified period
            recent_predictions = [
                p for p in self.prediction_history
                if datetime.fromisoformat(p['prediction_timestamp']) > cutoff_date
            ]
            
            if not recent_predictions:
                return {'message': f'No predictions found in the last {days} days'}
            
            # Calculate statistics
            total_predictions = len(recent_predictions)
            high_risk_count = sum(1 for p in recent_predictions if p['risk_category'] == 'high')
            medium_risk_count = sum(1 for p in recent_predictions if p['risk_category'] == 'medium')
            low_risk_count = sum(1 for p in recent_predictions if p['risk_category'] == 'low')
            
            avg_churn_probability = np.mean([p['churn_probability'] for p in recent_predictions])
            
            statistics = {
                'period_days': days,
                'total_predictions': total_predictions,
                'risk_distribution': {
                    'high_risk': {'count': high_risk_count, 'percentage': high_risk_count/total_predictions*100},
                    'medium_risk': {'count': medium_risk_count, 'percentage': medium_risk_count/total_predictions*100},
                    'low_risk': {'count': low_risk_count, 'percentage': low_risk_count/total_predictions*100}
                },
                'average_churn_probability': avg_churn_probability,
                'predictions_per_day': total_predictions / days,
                'model_name': self.model_name
            }
            
            return statistics
            
        except Exception as e:
            self.logger.error(f"Statistics calculation error: {str(e)}")
            return {'error': str(e)}
    
    def update_threshold(self, new_threshold: float):
        """Update prediction threshold"""
        if 0 <= new_threshold <= 1:
            self.config['prediction_threshold'] = new_threshold
            self.logger.info(f"Prediction threshold updated to {new_threshold}")
            return True
        else:
            self.logger.error("Threshold must be between 0 and 1")
            return False
    
    def create_api(self):
        """Create Flask API for predictions"""
        app = Flask(__name__)
        
        @app.route('/health', methods=['GET'])
        def health_check():
            return jsonify({
                'status': 'healthy',
                'model_name': self.model_name,
                'timestamp': datetime.now().isoformat()
            })
        
        @app.route('/predict', methods=['POST'])
        def predict():
            try:
                data = request.get_json()
                
                if not data:
                    return jsonify({'error': 'No data provided'}), 400
                
                # Single prediction
                if isinstance(data, dict):
                    result = self.predict_single(data)
                    return jsonify(result)
                
                # Batch prediction
                elif isinstance(data, list):
                    results = self.predict_batch(data)
                    return jsonify({'predictions': results})
                
                else:
                    return jsonify({'error': 'Invalid data format'}), 400
                    
            except Exception as e:
                self.logger.error(f"API prediction error: {str(e)}")
                return jsonify({'error': str(e)}), 500
        
        @app.route('/statistics', methods=['GET'])
        def statistics():
            days = request.args.get('days', 30, type=int)
            stats = self.get_prediction_statistics(days)
            return jsonify(stats)
        
        @app.route('/config', methods=['GET', 'POST'])
        def configuration():
            if request.method == 'GET':
                return jsonify(self.config)
            else:
                try:
                    new_config = request.get_json()
                    self.config.update(new_config)
                    self.save_config()
                    return jsonify({'message': 'Configuration updated successfully'})
                except Exception as e:
                    return jsonify({'error': str(e)}), 400
        
        return app

# Example usage and testing
if __name__ == "__main__":
    # Initialize prediction engine
    engine = PredictionEngine()
    
    print("Prediction Engine Module Ready!")
    
    # Example customer data
    sample_customer = {
        'customerID': 'CUST001',
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'No',
        'tenure': 12,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 75.5,
        'TotalCharges': 906.0
    }
    
    # Make prediction
    print("\nExample Prediction:")
    print("=" * 50)
    result = engine.predict_single(sample_customer)
    
    if result['status'] == 'success':
        print(f"Customer ID: {result['customer_id']}")
        print(f"Churn Probability: {result['churn_probability']:.3f}")
        print(f"Churn Prediction: {'Yes' if result['churn_prediction'] == 1 else 'No'}")
        print(f"Risk Category: {result['risk_category'].title()}")
        print(f"Retention Strategy: {result['retention_strategy']}")
    else:
        print(f"Prediction failed: {result['error']}")
    
    # Create API (commented out for demo)
    # app = engine.create_api()
    # app.run(host='0.0.0.0', port=5000, debug=True)
    
    print("\nAPI endpoints available when running:")
    print("  POST /predict - Single or batch predictions")
    print("  GET /statistics - Prediction statistics")
    print("  GET /health - Health check")
    print("  GET/POST /config - Configuration management")
