import pandas as pd
import numpy as np
import os

# 1.Ingest
df = pd.read_csv('data/raw_frailty_data.csv')

# 2.Process
df['Height_m'] = df['Height'] * 0.0254
df['Weight_kg'] = df['Weight'] * 0.45359237
df['BMI'] = round(df['Weight_kg'] / (df['Height_m'] ** 2), 2)
bins = [0, 29, 45, 60, 150]
labels = ["<30", "30-45", "46-60", ">60"]
df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels)
df['Frailty_binary'] = df['Frailty'].map({'Y': 1, 'N': 0}).astype('int8')
df = pd.get_dummies(df, columns=['AgeGroup'], prefix='AgeGroup')

df.to_csv('data/clean_frailty_data.csv', index=False)

# 3.EDA & Reporting
numeric_cols = df.select_dtypes(include=[np.number])
summary_stats = numeric_cols.agg(['mean', 'median', 'std']).T
correlation = df['Grip strength'].corr(df['Frailty_binary'])