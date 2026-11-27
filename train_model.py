
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load your dataset
df = pd.read_csv('Student_Performance_Dataset.csv')

# 2. Define features (excluding ID, current subject scores, and derived target labels)
categorical_cols = [
    'Gender',
    'Parental_Education',
    'Internet_Access',
    'Extracurricular_Activities'
]

numerical_cols = [
    'Age',
    'Class',
    'Study_Hours_Per_Day',
    'Attendance_Percentage',
    'Previous_Year_Score'
]

feature_cols = categorical_cols + numerical_cols
X = df[feature_cols]
y = df['Final_Percentage']

# 3. Build preprocessing + model pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', 'passthrough', numerical_cols)
    ]
)

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 4. Split data & train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model_pipeline.fit(X_train, y_train)

# 5. Evaluate
predictions = model_pipeline.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Pipeline trained successfully on {len(X_train)} records!")
print(f"Validation Mean Absolute Error (MAE): {mae:.2f}%")

# 6. Save the entire pipeline (encoder + model)
joblib.dump(model_pipeline, 'model.pkl')
print("Saved pipeline to model.pkl")