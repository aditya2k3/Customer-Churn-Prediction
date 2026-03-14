import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for customer churn prediction
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer_numeric = SimpleImputer(strategy='median')
        self.imputer_categorical = SimpleImputer(strategy='most_frequent')
        self.feature_columns = None
        self.target_column = 'Churn'
        
    def load_data(self, file_path):
        """Load and validate the dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Dataset loaded successfully: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def explore_data(self, df):
        """Comprehensive exploratory data analysis"""
        print("\n" + "="*50)
        print("DATA EXPLORATION REPORT")
        print("="*50)
        
        # Basic info
        print(f"\nDataset Shape: {df.shape}")
        print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data types
        print("\nData Types:")
        print(df.dtypes.value_counts())
        
        # Missing values
        missing_data = df.isnull().sum()
        missing_percent = (missing_data / len(df)) * 100
        missing_df = pd.DataFrame({
            'Missing Values': missing_data,
            'Percentage': missing_percent
        }).sort_values('Percentage', ascending=False)
        
        print("\nMissing Values Analysis:")
        print(missing_df[missing_df['Missing Values'] > 0])
        
        # Target variable distribution
        if self.target_column in df.columns:
            print(f"\nTarget Variable Distribution ({self.target_column}):")
            target_dist = df[self.target_column].value_counts()
            target_percent = df[self.target_column].value_counts(normalize=True) * 100
            for value, count in target_dist.items():
                print(f"  {value}: {count} ({target_percent[value]:.1f}%)")
        
        # Numerical features summary
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        print(f"\nNumerical Features Summary ({len(numeric_cols)} features):")
        print(df[numeric_cols].describe().transpose())
        
        # Categorical features summary
        categorical_cols = df.select_dtypes(include=['object']).columns
        print(f"\nCategorical Features Summary ({len(categorical_cols)} features):")
        for col in categorical_cols:
            unique_count = df[col].nunique()
            print(f"  {col}: {unique_count} unique values")
            if unique_count <= 10:
                print(f"    Values: {df[col].unique()}")
        
        return missing_df
    
    def visualize_data(self, df):
        """Create comprehensive visualizations"""
        # Set style
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Churn Distribution
        if self.target_column in df.columns:
            plt.subplot(3, 4, 1)
            df[self.target_column].value_counts().plot(kind='pie', autopct='%1.1f%%', 
                                                       colors=['lightcoral', 'lightblue'])
            plt.title('Churn Distribution')
            plt.ylabel('')
        
        # 2. Numerical Features Distribution
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:3]
        for i, col in enumerate(numeric_cols, 2):
            if i <= 4:
                plt.subplot(3, 4, i)
                df[col].hist(bins=30, alpha=0.7)
                plt.title(f'{col} Distribution')
                plt.xlabel(col)
                plt.ylabel('Frequency')
        
        # 3. Categorical Features vs Churn
        categorical_cols = df.select_dtypes(include=['object']).columns[:4]
        for i, col in enumerate(categorical_cols, 5):
            if i <= 8 and col != self.target_column:
                plt.subplot(3, 4, i)
                if self.target_column in df.columns:
                    pd.crosstab(df[col], df[self.target_column]).plot(kind='bar', ax=plt.gca())
                    plt.title(f'{col} vs Churn')
                    plt.xticks(rotation=45)
                    plt.legend(title='Churn')
        
        # 4. Correlation Matrix
        numeric_df = df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) > 1:
            plt.subplot(3, 4, 9)
            correlation_matrix = numeric_df.corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, fmt='.2f')
            plt.title('Correlation Matrix')
        
        # 5. Tenure vs Churn
        if 'tenure' in df.columns and self.target_column in df.columns:
            plt.subplot(3, 4, 10)
            df.boxplot(column='tenure', by=self.target_column, ax=plt.gca())
            plt.title('Tenure vs Churn')
            plt.suptitle('')
        
        # 6. Monthly Charges vs Churn
        if 'MonthlyCharges' in df.columns and self.target_column in df.columns:
            plt.subplot(3, 4, 11)
            df.boxplot(column='MonthlyCharges', by=self.target_column, ax=plt.gca())
            plt.title('Monthly Charges vs Churn')
            plt.suptitle('')
        
        # 7. Contract Type vs Churn
        if 'Contract' in df.columns and self.target_column in df.columns:
            plt.subplot(3, 4, 12)
            contract_churn = pd.crosstab(df['Contract'], df[self.target_column])
            contract_churn_pct = contract_churn.div(contract_churn.sum(axis=1), axis=0) * 100
            contract_churn_pct['Yes'].plot(kind='bar', color='orange', alpha=0.7)
            plt.title('Churn Rate by Contract Type')
            plt.ylabel('Churn Rate (%)')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('customer_churn_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("\nVisualization saved as 'customer_churn_exploration.png'")
    
    def clean_data(self, df):
        """Clean and preprocess the data"""
        print("\n" + "="*50)
        print("DATA CLEANING & PREPROCESSING")
        print("="*50)
        
        df_clean = df.copy()
        
        # Handle missing values
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        
        # Impute missing values
        if len(numeric_cols) > 0:
            df_clean[numeric_cols] = self.imputer_numeric.fit_transform(df_clean[numeric_cols])
            print(f"Imputed missing values in {len(numeric_cols)} numeric columns")
        
        if len(categorical_cols) > 0:
            df_clean[categorical_cols] = self.imputer_categorical.fit_transform(df_clean[categorical_cols])
            print(f"Imputed missing values in {len(categorical_cols)} categorical columns")
        
        # Handle TotalCharges conversion (common issue in Telco dataset)
        if 'TotalCharges' in df_clean.columns:
            df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
            df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)
            print("Converted TotalCharges to numeric and handled missing values")
        
        # Remove duplicates
        duplicates_before = df_clean.duplicated().sum()
        df_clean.drop_duplicates(inplace=True)
        duplicates_after = df_clean.duplicated().sum()
        print(f"Removed {duplicates_before - duplicates_after} duplicate rows")
        
        return df_clean
    
    def encode_categorical(self, df):
        """Encode categorical variables"""
        df_encoded = df.copy()
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        
        # Exclude target column from encoding
        if self.target_column in categorical_cols:
            categorical_cols = categorical_cols.drop(self.target_column)
        
        print(f"\nEncoding {len(categorical_cols)} categorical features:")
        
        for col in categorical_cols:
            unique_values = df_encoded[col].nunique()
            print(f"  {col}: {unique_values} unique values")
            
            if unique_values <= 2:
                # Binary encoding
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                self.label_encoders[col] = le
            else:
                # One-hot encoding for multi-category features
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
        
        # Encode target variable
        if self.target_column in df_encoded.columns:
            le_target = LabelEncoder()
            df_encoded[self.target_column] = le_target.fit_transform(df_encoded[self.target_column])
            self.label_encoders[self.target_column] = le_target
            print(f"  {self.target_column}: Encoded as 0/1")
        
        self.feature_columns = [col for col in df_encoded.columns if col != self.target_column]
        
        return df_encoded
    
    def scale_features(self, X_train, X_test):
        """Scale numerical features"""
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        # Scale only numerical columns
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns
        
        X_train_scaled[numerical_cols] = self.scaler.fit_transform(X_train_scaled[numerical_cols])
        X_test_scaled[numerical_cols] = self.scaler.transform(X_test_scaled[numerical_cols])
        
        print(f"Scaled {len(numerical_cols)} numerical features")
        
        return X_train_scaled, X_test_scaled
    
    def split_data(self, df, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataset")
        
        X = df.drop(self.target_column, axis=1)
        y = df[self.target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nData Split:")
        print(f"  Training set: {X_train.shape[0]} samples ({(1-test_size)*100:.0f}%)")
        print(f"  Test set: {X_test.shape[0]} samples ({test_size*100:.0f}%)")
        print(f"  Features: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def create_features(self, df):
        """Create additional features for better model performance"""
        df_featured = df.copy()
        
        # Create interaction features
        if 'tenure' in df_featured.columns and 'MonthlyCharges' in df_featured.columns:
            df_featured['TotalCharges_estimated'] = df_featured['tenure'] * df_featured['MonthlyCharges']
            print("Created feature: TotalCharges_estimated")
        
        if 'MonthlyCharges' in df_featured.columns and 'tenure' in df_featured.columns:
            df_featured['AvgMonthlyCharges'] = df_featured['MonthlyCharges'] / (df_featured['tenure'] + 1)
            print("Created feature: AvgMonthlyCharges")
        
        # Create tenure groups
        if 'tenure' in df_featured.columns:
            df_featured['TenureGroup'] = pd.cut(df_featured['tenure'], 
                                               bins=[0, 12, 24, 48, 60, 100], 
                                               labels=['0-12', '13-24', '25-48', '49-60', '60+'])
            print("Created feature: TenureGroup")
        
        # Create service count
        service_cols = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        available_service_cols = [col for col in service_cols if col in df_featured.columns]
        
        if available_service_cols:
            df_featured['ServiceCount'] = df_featured[available_service_cols].apply(
                lambda row: sum(1 for val in row if val in ['Yes', 1]), axis=1
            )
            print("Created feature: ServiceCount")
        
        return df_featured
    
    def preprocess_pipeline(self, file_path, create_visualizations=True):
        """Complete preprocessing pipeline"""
        print("Starting Data Preprocessing Pipeline...")
        
        # Load data
        df = self.load_data(file_path)
        if df is None:
            return None, None, None, None
        
        # Explore data
        missing_df = self.explore_data(df)
        
        # Create visualizations
        if create_visualizations:
            self.visualize_data(df)
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Create additional features
        df_featured = self.create_features(df_clean)
        
        # Encode categorical variables
        df_encoded = self.encode_categorical(df_featured)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(df_encoded)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        print("\n" + "="*50)
        print("PREPROCESSING COMPLETED SUCCESSFULLY")
        print("="*50)
        print(f"Final dataset shape: {df_encoded.shape}")
        print(f"Training features: {X_train_scaled.shape}")
        print(f"Test features: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test

# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Example with synthetic data (replace with actual file path)
    print("Data Preprocessing Module Ready!")
    print("Usage: preprocessor.preprocess_pipeline('your_dataset.csv')")
    
    # Create sample data for demonstration
    sample_data = {
        'customerID': [f'CUST{i:04d}' for i in range(1000)],
        'gender': np.random.choice(['Male', 'Female'], 1000),
        'SeniorCitizen': np.random.choice([0, 1], 1000, p=[0.9, 0.1]),
        'Partner': np.random.choice(['Yes', 'No'], 1000),
        'Dependents': np.random.choice(['Yes', 'No'], 1000),
        'tenure': np.random.randint(1, 72, 1000),
        'PhoneService': np.random.choice(['Yes', 'No'], 1000, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], 1000),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], 1000),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], 1000),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 1000),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], 1000),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 1000),
        'MonthlyCharges': np.random.uniform(20, 120, 1000),
        'TotalCharges': np.random.uniform(100, 8000, 1000),
        'Churn': np.random.choice(['Yes', 'No'], 1000, p=[0.27, 0.73])
    }
    
    # Create sample CSV
    sample_df = pd.DataFrame(sample_data)
    sample_df.to_csv('sample_customer_churn.csv', index=False)
    print("\nSample dataset 'sample_customer_churn.csv' created for demonstration!")
