import pandas as pd
class Analyzer:
    def __init__(self,data):
        self.data=data.copy()
    def descriptive_statistics(self):
        numeric_data = self.data.select_dtypes(include='number')
        numeric_data = numeric_data.drop(columns=['addref'], errors='ignore')
        return numeric_data.describe()
    def correlation_matrix(self):
        numeric_data=self.data.select_dtypes(include='number')
        numeric_data=numeric_data.drop(columns=['addref'],errors='ignore')
        return numeric_data.corr()
    def detect_outliers(self):
        numeric_data = self.data.select_dtypes(include='number')
        numeric_data=numeric_data.drop(columns=['addref'],errors='ignore')
        Q1=numeric_data.quantile(0.25)
        Q3=numeric_data.quantile(0.75)
        IQR = Q3-Q1
        return(
            (numeric_data<Q1-1.5*IQR)| (numeric_data>Q3+1.5*IQR)
        )

