# Heart Attack Prediction Demo (runs without external dataset)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Generate sample data (so no file needed)
np.random.seed(42)
df = pd.DataFrame({
    'age': np.random.randint(29, 77, 100),
    'sex': np.random.randint(0, 2, 100),
    'cp': np.random.randint(0, 4, 100),
    'trestbps': np.random.randint(90, 180, 100),
    'chol': np.random.randint(150, 350, 100),
    'fbs': np.random.randint(0, 2, 100),
    'restecg': np.random.randint(0, 2, 100),
    'thalach': np.random.randint(100, 200, 100),
    'exang': np.random.randint(0, 2, 100),
    'oldpeak': np.random.rand(100) * 5,
    'slope': np.random.randint(0, 3, 100),
    'ca': np.random.randint(0, 4, 100),
    'thal': np.random.randint(0, 3, 100),
    'target': np.random.randint(0, 2, 100)
})

# Split data
X = df.drop('target', axis=1)
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\n✔ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Predict for sample patient
sample_patient = np.array([[54, 1, 0, 140, 239, 0, 1, 160, 0, 1.2, 2, 0, 2]])
sample_scaled = scaler.transform(sample_patient)
pred = model.predict(sample_scaled)

print("\nPrediction for patient:", 
      "Heart Disease Risk" if pred[0] == 1 else "Healthy")
