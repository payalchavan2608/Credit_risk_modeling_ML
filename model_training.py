# Credit Risk Model Training Script
import pandas as pd
import sys
import sys

# Heavy scientific/ML imports may raise DLL errors on Windows if binary dependencies
# (like optimized BLAS/LAPACK) are missing. Import inside a try/except to provide
# a friendlier error message and guidance.
try:
    from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
    from sklearn.impute import SimpleImputer
except Exception as e:
    print("\nERROR importing scikit-learn or its dependencies:")
    print(str(e))
    print("\nOn Windows this often means SciPy/BLAS binaries are missing or incompatible.")
    print("Recommended fixes:\n 1) Install via conda: `conda install -c conda-forge scikit-learn scipy numpy pandas`\n 2) Or upgrade pip and install wheels: `python -m pip install -U pip` then `pip install -r requirements.txt`\nIf you want, I can provide the exact commands to run in PowerShell.")
    sys.exit(1)
import joblib
import warnings
import argparse
import os
warnings.filterwarnings('ignore')

def preprocess_data(data):
    """Preprocess the credit risk data"""
    # Handle missing values
    numerical_imputer = SimpleImputer(strategy='median')
    data['credit_history_length'] = numerical_imputer.fit_transform(data[['credit_history_length']]).flatten()
    
    categorical_imputer = SimpleImputer(strategy='most_frequent')
    data['savings_account'] = categorical_imputer.fit_transform(data[['savings_account']]).flatten()
    data['checking_account'] = categorical_imputer.fit_transform(data[['checking_account']]).flatten()
    
    # Feature engineering
    data['credit_to_income_ratio'] = data['credit_amount'] / data['income']
    data['monthly_payment'] = data['credit_amount'] / data['duration']
    data['age_group'] = pd.cut(data['age'], bins=[0, 25, 35, 50, 80], labels=['Young', 'Adult', 'Middle', 'Senior'])
    data['income_group'] = pd.cut(data['income'], bins=5, labels=['Low', 'Below_Avg', 'Average', 'Above_Avg', 'High'])
    
    return data

def train_models(X_train, X_test, y_train, y_test):
    """Train and evaluate multiple models with hyperparameter tuning"""
    
    models = {
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {'C': [0.1, 1, 10], 'penalty': ['l2']}
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5],
                'class_weight': ['balanced', None]
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100],
                'learning_rate': [0.1, 0.2],
                'max_depth': [3, 5]
            }
        }
    }
    
    best_models = {}
    results = {}
    
    for name, config in models.items():
        print(f"\nTraining {name}...")
        
        # Hyperparameter tuning
        grid_search = GridSearchCV(
            config['model'], 
            config['params'], 
            cv=3, 
            scoring='roc_auc',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'model': best_model,
            'best_params': grid_search.best_params_,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std()
        }
        
        print(f"Best Parameters: {grid_search.best_params_}")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test AUC: {auc_score:.4f}")
        print(f"CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return results

def main():
    """Main training pipeline"""
    print("=== CREDIT RISK MODEL TRAINING PIPELINE ===")
    parser = argparse.ArgumentParser(description='Train credit risk models using a CSV dataset.')
    parser.add_argument('--data-path', required=False, default=None, help='Path to the credit risk CSV dataset')
    args = parser.parse_args()

    data_path = args.data_path
    # If user did not provide a path, try to find credit_risk_dataset.csv in the script directory
    if data_path is None:
        default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'credit_risk_dataset.csv')
        if os.path.exists(default_path):
            data_path = default_path
            print(f"No --data-path provided. Found local dataset at: {data_path}")
        else:
            raise ValueError("No dataset path provided and no local 'credit_risk_dataset.csv' found. Please run the script with --data-path <path-to-csv>.")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    # Step 1: Load dataset from provided path
    print(f"\n1. Loading dataset from: {data_path}")
    data = pd.read_csv(data_path)
    print(f"Dataset loaded with shape: {data.shape}")
    data_loaded_from_path = True
    
    # Step 2: Preprocess data
    print("\n2. Preprocessing data...")
    data = preprocess_data(data)
    
    # Step 3: Prepare features and target
    X = data.drop('credit_risk', axis=1)
    y = data['credit_risk']
    
    # Step 4: Encode categorical variables
    categorical_cols = ['purpose', 'employment_status', 'housing', 'savings_account', 
                       'checking_account', 'age_group', 'income_group']
    
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Step 5: Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                        random_state=42, stratify=y)
    
    # Step 6: Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    # Step 7: Train models
    print("\n3. Training models with hyperparameter tuning...")
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Step 8: Select best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['cv_auc_mean'])
    best_model = results[best_model_name]['model']
    
    print(f"\n4. Best Model: {best_model_name}")
    print(f"CV AUC Score: {results[best_model_name]['cv_auc_mean']:.4f}")
    
    # Step 9: Feature importance
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Important Features:")
        print(feature_importance.head(10))
    
    # Step 10: Save model artifacts
    model_artifacts = {
        'model': best_model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': list(X.columns),
        'categorical_cols': categorical_cols,
        'model_performance': results[best_model_name]
    }
    
    joblib.dump(model_artifacts, 'credit_risk_model.pkl')
    # Only save the dataset CSV if it was generated by this script (not when loaded from a user path)
    try:
        if not ('data_loaded_from_path' in locals() and data_loaded_from_path):
            data.to_csv('credit_risk_dataset.csv', index=False)
    except Exception:
        # If anything goes wrong determining provenance, don't overwrite user's files.
        pass
    
    print(f"\nModel artifacts saved:")
    print("- credit_risk_model.pkl (trained model and preprocessors)")
    print("- credit_risk_dataset.csv (dataset)")
    
    return model_artifacts

if __name__ == "__main__":
    main()