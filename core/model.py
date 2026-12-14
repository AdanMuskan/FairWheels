import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

class PriceModel:
    def __init__(self):
        self.model=RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    def train(self, data):
        data=data.copy()
        if 'use_for_training' not in data.columns:
            raise ValueError("use_for_training column is missing.")
        mask = data['use_for_training'].astype(str).str.lower()=='true'
        data = data[mask].copy()
        data=data.drop_duplicates(subset=['make','model','year','engine','transmission','mileage','price'])
        data['price']=pd.to_numeric(data['price'],errors='coerce')
        data=data.dropna(subset=['price'])
        data=data[data['price']>=0]
        if len(data)<2:
            raise ValueError('Not enough valid rows for model training.')
        y=np.log1p(data['price'])
        X=data.drop(
            columns=['price','price_outlier','use_for_training','addref','engine_outlier'],
            errors='ignore'
        )
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
        X_train=pd.get_dummies(X_train, drop_first=True)
        X_test=pd.get_dummies(X_test, drop_first=True)
        X_test=X_test.reindex(columns=X_train.columns,fill_value=0)
        self.model.fit(X_train,y_train)
        predictions = np.expm1(self.model.predict(X_test))
        actual = np.expm1(y_test)
        baseline = np.full(
            len(actual),
            np.expm1(y_train.median())
        )
        return {
            'MAE': mean_absolute_error(actual, predictions),
            'R2': r2_score(actual, predictions),
            'Baseline MAE': mean_absolute_error(actual, baseline),
            'Training rows': len(X_train),
            'Testing rows': len(X_test)
        } 
