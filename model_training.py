import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
import lightgbm as lgb
from sklearn.utils.class_weight import compute_class_weight
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    """
    Comprehensive machine learning model training pipeline
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_importance = {}
        self.training_history = {}
        
    def initialize_models(self):
        """Initialize various ML models with default parameters"""
        models = {
            'Logistic Regression': LogisticRegression(
                random_state=42, max_iter=1000, class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                random_state=42, class_weight='balanced', n_estimators=100
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                random_state=42, n_estimators=100
            ),
            'XGBoost': xgb.XGBClassifier(
                random_state=42, eval_metric='logloss', use_label_encoder=False
            ),
            'LightGBM': lgb.LGBMClassifier(
                random_state=42, verbose=-1
            ),
            'Neural Network': MLPClassifier(
                random_state=42, max_iter=1000, hidden_layer_sizes=(100, 50)
            ),
            'SVM': SVC(
                random_state=42, probability=True, class_weight='balanced'
            )
        }
        
        self.models = models
        print(f"Initialized {len(models)} machine learning models")
        return models
    
    def train_models(self, X_train, y_train, cv_folds=5):
        """Train all models with cross-validation"""
        print("\n" + "="*60)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Perform cross-validation
                cv_scores = cross_val_score(
                    model, X_train, y_train, 
                    cv=cv_folds, 
                    scoring='roc_auc',
                    n_jobs=-1
                )
                
                # Fit the model on full training data
                model.fit(X_train, y_train)
                
                # Store results
                results[name] = {
                    'cv_scores': cv_scores,
                    'mean_score': cv_scores.mean(),
                    'std_score': cv_scores.std(),
                    'model': model
                }
                
                print(f"  CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                
                # Store feature importance if available
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[name] = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    self.feature_importance[name] = np.abs(model.coef_[0])
                
            except Exception as e:
                print(f"  Error training {name}: {str(e)}")
                continue
        
        # Find best model
        if results:
            best_name = max(results.keys(), key=lambda x: results[x]['mean_score'])
            self.best_model = results[best_name]['model']
            self.best_model_name = best_name
            
            print(f"\n🏆 Best Model: {best_name}")
            print(f"   ROC-AUC Score: {results[best_name]['mean_score']:.4f}")
        
        self.training_history = results
        return results
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='XGBoost', tuning_method='random'):
        """Perform hyperparameter tuning for the best model"""
        print(f"\n" + "="*60)
        print(f"HYPERPARAMETER TUNING - {model_name}")
        print("="*60)
        
        # Define parameter grids for different models
        param_grids = {
            'XGBoost': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'min_child_weight': [1, 3, 5]
            },
            'Random Forest': {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            },
            'Gradient Boosting': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.6, 0.8, 1.0]
            },
            'Logistic Regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        if model_name not in param_grids:
            print(f"No parameter grid defined for {model_name}")
            return None
        
        # Get the base model
        base_model = self.models.get(model_name)
        if base_model is None:
            print(f"Model {model_name} not found")
            return None
        
        param_grid = param_grids[model_name]
        
        # Choose tuning method
        if tuning_method == 'grid':
            search = GridSearchCV(
                base_model, param_grid, 
                cv=5, scoring='roc_auc', 
                n_jobs=-1, verbose=1
            )
        else:  # random search
            search = RandomizedSearchCV(
                base_model, param_grid, 
                n_iter=50, cv=5, scoring='roc_auc', 
                n_jobs=-1, verbose=1, random_state=42
            )
        
        print(f"Performing {tuning_method} search...")
        search.fit(X_train, y_train)
        
        print(f"\nBest Parameters:")
        for param, value in search.best_params_.items():
            print(f"  {param}: {value}")
        
        print(f"\nBest CV Score: {search.best_score_:.4f}")
        
        # Update the best model
        self.best_model = search.best_estimator_
        self.best_model_name = f"{model_name} (Tuned)"
        
        # Update feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance[self.best_model_name] = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            self.feature_importance[self.best_model_name] = np.abs(self.best_model.coef_[0])
        
        return search.best_estimator_, search.best_params_, search.best_score_
    
    def ensemble_models(self, X_train, y_train):
        """Create an ensemble of top performing models"""
        print("\n" + "="*60)
        print("CREATING ENSEMBLE MODEL")
        print("="*60)
        
        # Get top 3 models based on CV scores
        sorted_models = sorted(
            self.training_history.items(), 
            key=lambda x: x[1]['mean_score'], 
            reverse=True
        )[:3]
        
        print("Top 3 models for ensemble:")
        for i, (name, results) in enumerate(sorted_models, 1):
            print(f"  {i}. {name}: {results['mean_score']:.4f}")
        
        # Create ensemble using voting classifier
        from sklearn.ensemble import VotingClassifier
        
        estimators = [(name, results['model']) for name, results in sorted_models]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',  # Use probability predictions
            n_jobs=-1
        )
        
        print("\nTraining ensemble model...")
        ensemble.fit(X_train, y_train)
        
        # Evaluate ensemble
        cv_scores = cross_val_score(
            ensemble, X_train, y_train, 
            cv=5, scoring='roc_auc', n_jobs=-1
        )
        
        print(f"Ensemble CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Update best model if ensemble is better
        if not self.best_model or cv_scores.mean() > max(
            results['mean_score'] for results in self.training_history.values()
        ):
            self.best_model = ensemble
            self.best_model_name = "Ensemble Model"
            print("🏆 Ensemble is now the best model!")
        
        return ensemble
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """Comprehensive model evaluation"""
        print(f"\n" + "="*60)
        print(f"EVALUATION - {model_name}")
        print("="*60)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Basic metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"Performance Metrics:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Churn', 'Churn'], 
                   yticklabels=['No Churn', 'Churn'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_").lower()}.png', dpi=300)
        plt.show()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'roc_curve_{model_name.replace(" ", "_").lower()}.png', dpi=300)
        plt.show()
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def plot_feature_importance(self, feature_names, top_n=20):
        """Plot feature importance for the best model"""
        if self.best_model_name not in self.feature_importance:
            print("No feature importance available for the best model")
            return
        
        print(f"\n" + "="*60)
        print(f"FEATURE IMPORTANCE - {self.best_model_name}")
        print("="*60)
        
        importance = self.feature_importance[self.best_model_name]
        
        # Create DataFrame for visualization
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(12, 8))
        top_features = feature_importance_df.head(top_n)
        
        sns.barplot(data=top_features, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance - {self.best_model_name}')
        plt.xlabel('Importance Score')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Top {min(10, len(feature_importance_df))} Important Features:")
        for i, (_, row) in enumerate(feature_importance_df.head(10).iterrows(), 1):
            print(f"  {i}. {row['feature']}: {row['importance']:.4f}")
        
        return feature_importance_df
    
    def save_model(self, filename='best_churn_model.pkl'):
        """Save the best trained model"""
        if self.best_model is None:
            print("No model to save. Please train a model first.")
            return
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history
        }
        
        joblib.dump(model_data, filename)
        print(f"Model saved as '{filename}'")
        return filename
    
    def load_model(self, filename='best_churn_model.pkl'):
        """Load a saved model"""
        try:
            model_data = joblib.load(filename)
            self.best_model = model_data['model']
            self.best_model_name = model_data['model_name']
            self.feature_importance = model_data.get('feature_importance', {})
            self.training_history = model_data.get('training_history', {})
            
            print(f"Model loaded successfully: {self.best_model_name}")
            return True
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False
    
    def training_summary(self):
        """Print a comprehensive training summary"""
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        
        if not self.training_history:
            print("No training history available.")
            return
        
        print("Model Performance Comparison:")
        print("-" * 60)
        print(f"{'Model':<20} {'ROC-AUC':<10} {'Std Dev':<10}")
        print("-" * 60)
        
        sorted_models = sorted(
            self.training_history.items(), 
            key=lambda x: x[1]['mean_score'], 
            reverse=True
        )
        
        for name, results in sorted_models:
            print(f"{name:<20} {results['mean_score']:.4f}    {results['std_score']:.4f}")
        
        if self.best_model_name:
            print(f"\n🏆 Best Model: {self.best_model_name}")
            best_score = max(results['mean_score'] for results in self.training_history.values())
            print(f"📊 Best ROC-AUC Score: {best_score:.4f}")

# Example usage
if __name__ == "__main__":
    # Initialize trainer
    trainer = ModelTrainer()
    
    print("Model Training Module Ready!")
    print("Usage:")
    print("1. trainer.initialize_models()")
    print("2. trainer.train_models(X_train, y_train)")
    print("3. trainer.hyperparameter_tuning(X_train, y_train, 'XGBoost')")
    print("4. trainer.evaluate_model(trainer.best_model, X_test, y_test)")
    print("5. trainer.save_model()")
