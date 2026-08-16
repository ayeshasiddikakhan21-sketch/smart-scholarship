import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# Load dataset
df = pd.read_csv("dataset.csv")

print("Dataset loaded successfully!")
print(df.head())


# Separate input and output
X = df.drop("eligible", axis=1)
y = df["eligible"]


# Columns
categorical_features = ["category"]

numerical_features = [
    "income",
    "cgpa",
    "attendance",
    "previous_marks",
    "family_members",
    "backlogs"
]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "category",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# Machine Learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Create pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Train model
pipeline.fit(X_train, y_train)


# Test model
y_pred = pipeline.predict(X_test)


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel training completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")


# Create model folder
import os
os.makedirs("model", exist_ok=True)


# Save model
joblib.dump(
    pipeline,
    "model/scholarship_model.pkl"
)

print("\nModel saved successfully!")
print("File: model/scholarship_model.pkl")