import os
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'xg_model.pkl')
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic_set_pieces.csv')

def train_and_evaluate():
    """Trains Logistic Regression model from synthetic data to achieve benchmark metrics."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data not found at {DATA_PATH}. Run dataset_gen.py first.")
        
    df = pd.read_csv(DATA_PATH)
    
    X = df[['angle', 'distance', 'density', 'delivery', 'attackers']]
    y = df['is_goal']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize LR model with matching weights concept (Scikit does this via optimization)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("=" * 40)
    print("XG Model Validation Metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC:  {roc_auc:.4f}")
    
    if accuracy >= 0.78 and roc_auc >= 0.81:
        print("SUCCESS: Metrics meet or exceed paper's baseline.")
    else:
        print("WARNING: Metrics below benchmark thresholds.")
    print("=" * 40)
        
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
        
    return model, accuracy, roc_auc

def load_model():
    """Loads the trained ML model."""
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Attempting to train...")
        train_and_evaluate()
        
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

def predict_xg(features):
    """
    Predict Expected Goals (xG) given a dictionary of features.
    Required keys: 'angle', 'distance', 'density', 'delivery', 'attackers'
    """
    model = load_model()
    # Ensure correct column order matching X_train
    df_features = pd.DataFrame([features], columns=['angle', 'distance', 'density', 'delivery', 'attackers'])
    prob = model.predict_proba(df_features)[0][1]
    return prob

if __name__ == "__main__":
    train_and_evaluate()
