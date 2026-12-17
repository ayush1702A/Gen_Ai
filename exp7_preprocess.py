# Experiment No. 7: Data Preprocessing using Python (Missing values, Normalization, Encoding)

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# 1. Create raw dataset with missing values & categorical columns
df = pd.DataFrame({
    'Age': [22, np.nan, 35, 28, np.nan],
    'Salary': [45000, 54000, np.nan, 62000, 50000],
    'Department': ['AI', 'Cloud', 'AI', 'Security', 'Cloud']
})
print("Original Dataset:\n", df, "\n")

# 2. Handle Missing Values (Mean Imputation)
imputer = SimpleImputer(strategy='mean')
df[['Age', 'Salary']] = imputer.fit_transform(df[['Age', 'Salary']])

# 3. Min-Max Normalization [0, 1]
scaler = MinMaxScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])

# 4. One-Hot Encoding for Categorical Feature
encoder = OneHotEncoder(sparse_output=False)
encoded_dept = encoder.fit_transform(df[['Department']])
dept_cols = encoder.get_feature_names_out(['Department'])

final_df = pd.concat([df[['Age', 'Salary']], pd.DataFrame(encoded_dept, columns=dept_cols)], axis=1)
print("Preprocessed Dataset:\n", final_df.round(3))
