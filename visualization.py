
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

# Model performance data
models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "SVM"
]

accuracy = [83.33, 68.33, 86.67, 88.33, 85.00]
precision = [84.6, 68.0, 88.5, 92.0, 88.0]
recall = [78.6, 60.7, 82.1, 82.1, 78.6]
f1 = [81.5, 64.2, 85.2, 86.8, 83.0]

# Accuracy Comparison
plt.figure(figsize=(9, 5))
plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("accuracy_comparison.png")
plt.show()

# Performance Comparison
df = pd.DataFrame({
    "Model": models,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
})

df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("performance_comparison.png")
plt.show()

print("Graphs generated successfully!")
