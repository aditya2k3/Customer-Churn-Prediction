import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report,
    average_precision_score
)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization toolkit
    """
    
    def __init__(self):
        self.evaluation_results = {}
        self.visualization_data = {}
        
    def comprehensive_evaluation(self, model, X_test, y_test, model_name="Model"):
        """Perform comprehensive model evaluation"""
        print(f"\n" + "="*70)
        print(f"COMPREHENSIVE MODEL EVALUATION - {model_name}")
        print("="*70)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Store results
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'actual': y_test
        }
        
        # Print detailed results
        self.print_evaluation_report(metrics, model_name)
        
        return metrics
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate all evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'average_precision': average_precision_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred, output_dict=True)
        }
        
        # Calculate additional metrics
        tn, fp, fn, tp = metrics['confusion_matrix'].ravel()
        metrics.update({
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0
        })
        
        return metrics
    
    def print_evaluation_report(self, metrics, model_name):
        """Print detailed evaluation report"""
        print(f"\n📊 PERFORMANCE METRICS - {model_name}")
        print("-" * 50)
        print(f"Accuracy:           {metrics['accuracy']:.4f}")
        print(f"Precision:          {metrics['precision']:.4f}")
        print(f"Recall:             {metrics['recall']:.4f}")
        print(f"F1-Score:           {metrics['f1_score']:.4f}")
        print(f"ROC-AUC:            {metrics['roc_auc']:.4f}")
        print(f"Avg Precision:      {metrics['average_precision']:.4f}")
        print(f"Specificity:        {metrics['specificity']:.4f}")
        print(f"Sensitivity:        {metrics['sensitivity']:.4f}")
        
        print(f"\n📈 CONFUSION MATRIX")
        print("-" * 50)
        cm = metrics['confusion_matrix']
        print(f"                Predicted")
        print(f"                Churn   No Churn")
        print(f"Actual Churn     {cm[1,1]:6d}   {cm[1,0]:6d}")
        print(f"Actual No Churn  {cm[0,1]:6d}   {cm[0,0]:6d}")
        
        print(f"\n💰 BUSINESS METRICS")
        print("-" * 50)
        print(f"True Positives (Correctly Identified Churn):    {metrics['true_positives']}")
        print(f"False Negatives (Missed Churn):                 {metrics['false_negatives']}")
        print(f"True Negatives (Correctly Identified No Churn): {metrics['true_negatives']}")
        print(f"False Positives (Incorrectly Flagged Churn):   {metrics['false_positives']}")
        
        # Business impact calculation (example)
        avg_customer_value = 1000  # Example: $1000 annual value per customer
        retention_cost = 100       # Example: $100 cost to retain a customer
        
        potential_savings = metrics['true_positives'] * avg_customer_value
        retention_costs = (metrics['true_positives'] + metrics['false_positives']) * retention_cost
        net_value = potential_savings - retention_costs
        
        print(f"\nEstimated Business Impact:")
        print(f"  Potential Revenue Saved:   ${potential_savings:,.0f}")
        print(f"  Retention Costs:           ${retention_costs:,.0f}")
        print(f"  Net Value:                 ${net_value:,.0f}")
    
    def create_visualization_dashboard(self, model_names=None):
        """Create comprehensive visualization dashboard"""
        if not self.evaluation_results:
            print("No evaluation results available. Run comprehensive_evaluation first.")
            return
        
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        # Create subplot figure
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'ROC Curves Comparison', 'Precision-Recall Curves',
                'Confusion Matrices', 'Model Performance Metrics',
                'Calibration Curves', 'Threshold Analysis'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        colors = px.colors.qualitative.Set1
        
        # 1. ROC Curves
        for i, model_name in enumerate(model_names):
            if model_name in self.evaluation_results:
                result = self.evaluation_results[model_name]
                fpr, tpr, _ = roc_curve(result['actual'], result['probabilities'])
                
                fig.add_trace(
                    go.Scatter(
                        x=fpr, y=tpr,
                        mode='lines',
                        name=f'{model_name} (AUC = {result["metrics"]["roc_auc"]:.3f})',
                        line=dict(color=colors[i % len(colors)])
                    ),
                    row=1, col=1
                )
        
        # Add diagonal line for random classifier
        fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(dash='dash', color='gray')
            ),
            row=1, col=1
        )
        
        # 2. Precision-Recall Curves
        for i, model_name in enumerate(model_names):
            if model_name in self.evaluation_results:
                result = self.evaluation_results[model_name]
                precision, recall, _ = precision_recall_curve(result['actual'], result['probabilities'])
                
                fig.add_trace(
                    go.Scatter(
                        x=recall, y=precision,
                        mode='lines',
                        name=f'{model_name} (AP = {result["metrics"]["average_precision"]:.3f})',
                        line=dict(color=colors[i % len(colors)])
                    ),
                    row=1, col=2
                )
        
        # 3. Performance Metrics Comparison
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        model_metrics = []
        
        for model_name in model_names:
            if model_name in self.evaluation_results:
                for metric in metrics_to_compare:
                    model_metrics.append({
                        'Model': model_name,
                        'Metric': metric.replace('_', ' ').title(),
                        'Value': self.evaluation_results[model_name]['metrics'][metric]
                    })
        
        metrics_df = pd.DataFrame(model_metrics)
        
        for i, metric in enumerate(metrics_to_compare):
            metric_data = metrics_df[metrics_df['Metric'] == metric.replace('_', ' ').title()]
            fig.add_trace(
                go.Bar(
                    x=metric_data['Model'],
                    y=metric_data['Value'],
                    name=metric.replace('_', ' ').title(),
                    marker_color=colors[i % len(colors)]
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title='Model Evaluation Dashboard',
            height=1200,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
        fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
        fig.update_xaxes(title_text="Recall", row=1, col=2)
        fig.update_yaxes(title_text="Precision", row=1, col=2)
        fig.update_xaxes(title_text="Models", row=2, col=2)
        fig.update_yaxes(title_text="Score", row=2, col=2)
        
        # Save interactive plot
        pyo.plot(fig, filename='model_evaluation_dashboard.html', auto_open=False)
        print("Interactive dashboard saved as 'model_evaluation_dashboard.html'")
        
        return fig
    
    def plot_confusion_matrices(self, model_names=None):
        """Create confusion matrix visualizations"""
        if not self.evaluation_results:
            print("No evaluation results available.")
            return
        
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        n_models = len(model_names)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for i, model_name in enumerate(model_names):
            if model_name in self.evaluation_results:
                cm = self.evaluation_results[model_name]['metrics']['confusion_matrix']
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                           xticklabels=['No Churn', 'Churn'],
                           yticklabels=['No Churn', 'Churn'],
                           ax=axes[i])
                
                axes[i].set_title(f'Confusion Matrix\n{model_name}')
                axes[i].set_ylabel('Actual')
                axes[i].set_xlabel('Predicted')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def threshold_analysis(self, model_name, thresholds=np.arange(0.1, 1.0, 0.1)):
        """Analyze model performance at different thresholds"""
        if model_name not in self.evaluation_results:
            print(f"No results available for {model_name}")
            return
        
        result = self.evaluation_results[model_name]
        y_true = result['actual']
        y_pred_proba = result['probabilities']
        
        threshold_results = []
        
        for threshold in thresholds:
            y_pred_thresh = (y_pred_proba >= threshold).astype(int)
            
            metrics = {
                'threshold': threshold,
                'accuracy': accuracy_score(y_true, y_pred_thresh),
                'precision': precision_score(y_true, y_pred_thresh),
                'recall': recall_score(y_true, y_pred_thresh),
                'f1_score': f1_score(y_true, y_pred_thresh)
            }
            
            threshold_results.append(metrics)
        
        # Create DataFrame for visualization
        threshold_df = pd.DataFrame(threshold_results)
        
        # Plot threshold analysis
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Metrics vs Threshold
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for i, metric in enumerate(metrics_to_plot):
            row, col = i // 2, i % 2
            axes[row, col].plot(threshold_df['threshold'], threshold_df[metric], 
                               marker='o', linewidth=2)
            axes[row, col].set_title(f'{metric.replace("_", " ").title()} vs Threshold')
            axes[row, col].set_xlabel('Threshold')
            axes[row, col].set_ylabel(metric.replace("_", " ").title())
            axes[row, col].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'threshold_analysis_{model_name.replace(" ", "_").lower()}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find optimal threshold (maximizing F1-score)
        optimal_threshold = threshold_df.loc[threshold_df['f1_score'].idxmax(), 'threshold']
        print(f"\nOptimal threshold for {model_name}: {optimal_threshold:.3f}")
        print(f"F1-Score at optimal threshold: {threshold_df['f1_score'].max():.4f}")
        
        return threshold_df, optimal_threshold
    
    def calibration_analysis(self, model_names=None):
        """Analyze model calibration"""
        if not self.evaluation_results:
            print("No evaluation results available.")
            return
        
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        plt.figure(figsize=(10, 8))
        
        for model_name in model_names:
            if model_name in self.evaluation_results:
                result = self.evaluation_results[model_name]
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    result['actual'], result['probabilities'], n_bins=10
                )
                
                plt.plot(mean_predicted_value, fraction_of_positives, "s-", 
                        label=f"{model_name}", linewidth=2, markersize=6)
        
        # Perfect calibration line
        plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        
        plt.xlabel('Mean predicted probability')
        plt.ylabel('Fraction of positives')
        plt.title('Calibration Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('calibration_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def business_impact_analysis(self, model_name, customer_value=1000, retention_cost=100):
        """Analyze business impact of the model"""
        if model_name not in self.evaluation_results:
            print(f"No results available for {model_name}")
            return
        
        metrics = self.evaluation_results[model_name]['metrics']
        
        tp, fp, fn, tn = metrics['true_positives'], metrics['false_positives'], metrics['false_negatives'], metrics['true_negatives']
        
        # Calculate business metrics
        total_customers = tp + fp + fn + tn
        actual_churn_rate = (tp + fn) / total_customers
        predicted_churn_rate = (tp + fp) / total_customers
        
        # Revenue calculations
        revenue_saved = tp * customer_value
        revenue_lost_fn = fn * customer_value
        unnecessary_retention_cost = fp * retention_cost
        necessary_retention_cost = tp * retention_cost
        
        total_retention_cost = necessary_retention_cost + unnecessary_retention_cost
        net_roi = (revenue_saved - total_retention_cost) / total_retention_cost * 100
        
        print(f"\n" + "="*60)
        print(f"BUSINESS IMPACT ANALYSIS - {model_name}")
        print("="*60)
        
        print(f"\n📊 Customer Statistics:")
        print(f"  Total Customers:        {total_customers:,}")
        print(f"  Actual Churn Rate:      {actual_churn_rate:.2%}")
        print(f"  Predicted Churn Rate:   {predicted_churn_rate:.2%}")
        
        print(f"\n💰 Financial Impact:")
        print(f"  Revenue Saved (TP):     ${revenue_saved:,.0f}")
        print(f"  Revenue Lost (FN):      ${revenue_lost_fn:,.0f}")
        print(f"  Retention Costs:        ${total_retention_cost:,.0f}")
        print(f"    - Necessary (TP):      ${necessary_retention_cost:,.0f}")
        print(f"    - Unnecessary (FP):   ${unnecessary_retention_cost:,.0f}")
        
        print(f"\n📈 ROI Analysis:")
        print(f"  Net Revenue Impact:     ${revenue_saved - total_retention_cost:,.0f}")
        print(f"  ROI:                    {net_roi:.1f}%")
        print(f"  Cost per Saved Customer: ${necessary_retention_cost/tp:.2f}")
        
        # Create business impact visualization
        categories = ['Revenue Saved', 'Revenue Lost', 'Retention Costs']
        values = [revenue_saved, -revenue_lost_fn, -total_retention_cost]
        colors = ['green', 'red', 'orange']
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(categories, values, color=colors, alpha=0.7)
        plt.title(f'Business Impact Analysis - {model_name}')
        plt.ylabel('Amount ($)')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + (height*0.01 if height > 0 else height*0.01),
                    f'${value:,.0f}', ha='center', va='bottom' if height > 0 else 'top')
        
        plt.tight_layout()
        plt.savefig(f'business_impact_{model_name.replace(" ", "_").lower()}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'revenue_saved': revenue_saved,
            'revenue_lost': revenue_lost_fn,
            'retention_cost': total_retention_cost,
            'roi': net_roi,
            'net_impact': revenue_saved - total_retention_cost
        }
    
    def generate_evaluation_report(self, model_names=None, filename='model_evaluation_report.txt'):
        """Generate comprehensive text report"""
        if not self.evaluation_results:
            print("No evaluation results available.")
            return
        
        if model_names is None:
            model_names = list(self.evaluation_results.keys())
        
        with open(filename, 'w') as f:
            f.write("MODEL EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            for model_name in model_names:
                if model_name in self.evaluation_results:
                    metrics = self.evaluation_results[model_name]['metrics']
                    
                    f.write(f"MODEL: {model_name}\n")
                    f.write("-" * 30 + "\n")
                    f.write(f"Accuracy:           {metrics['accuracy']:.4f}\n")
                    f.write(f"Precision:          {metrics['precision']:.4f}\n")
                    f.write(f"Recall:             {metrics['recall']:.4f}\n")
                    f.write(f"F1-Score:           {metrics['f1_score']:.4f}\n")
                    f.write(f"ROC-AUC:            {metrics['roc_auc']:.4f}\n")
                    f.write(f"Average Precision:  {metrics['average_precision']:.4f}\n")
                    f.write(f"Specificity:        {metrics['specificity']:.4f}\n")
                    f.write(f"Sensitivity:        {metrics['sensitivity']:.4f}\n\n")
                    
                    f.write("Confusion Matrix:\n")
                    cm = metrics['confusion_matrix']
                    f.write(f"                Predicted\n")
                    f.write(f"                Churn   No Churn\n")
                    f.write(f"Actual Churn     {cm[1,1]:6d}   {cm[1,0]:6d}\n")
                    f.write(f"Actual No Churn  {cm[0,1]:6d}   {cm[0,0]:6d}\n\n")
                    
                    f.write("Classification Report:\n")
                    report = metrics['classification_report']
                    for class_name in ['0', '1']:
                        if class_name in report:
                            class_metrics = report[class_name]
                            f.write(f"Class {class_name}:\n")
                            f.write(f"  Precision: {class_metrics['precision']:.4f}\n")
                            f.write(f"  Recall:    {class_metrics['recall']:.4f}\n")
                            f.write(f"  F1-Score:  {class_metrics['f1-score']:.4f}\n")
                    f.write("\n" + "=" * 50 + "\n\n")
        
        print(f"Evaluation report saved as '{filename}'")

# Example usage
if __name__ == "__main__":
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    print("Model Evaluation Module Ready!")
    print("Usage:")
    print("1. evaluator.comprehensive_evaluation(model, X_test, y_test, 'Model Name')")
    print("2. evaluator.create_visualization_dashboard()")
    print("3. evaluator.business_impact_analysis('Model Name')")
    print("4. evaluator.generate_evaluation_report()")
