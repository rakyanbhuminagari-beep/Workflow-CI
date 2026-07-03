import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn
import os
import shutil

if __name__ == "__main__":
    df = pd.read_csv('telco_churn_preprocessed.csv')
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    if os.path.exists("saved_model"):
        shutil.rmtree("saved_model")
        

    mlflow.sklearn.save_model(model, "saved_model")