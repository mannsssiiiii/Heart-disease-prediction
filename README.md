# Heart Disease Prediction Using Machine Learning

## Project Overview
This project predicts the possibility of heart disease using Machine Learning algorithms. It uses patient medical attributes to classify whether a person may have heart disease or not.

The project also includes a Streamlit-based web application where users can enter medical details and get a prediction.

**Note:** This project is developed for educational purposes only and is not a substitute for professional medical advice or diagnosis.

## Objectives
- Predict the possibility of heart disease using patient data.
- Apply and compare multiple Machine Learning algorithms.
- Evaluate models using performance metrics.
- Develop an interactive web application using Streamlit.

## Dataset
The project uses the Cleveland Heart Disease dataset.

- Original dataset: 303 records.
- Records after removing missing values: 297.
- Input features: 13 medical attributes.
- Target variable: Heart disease presence or absence.

The target values are converted into two classes:
- `0` – No Heart Disease
- `1` – Heart Disease

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Machine Learning Algorithms
The following algorithms were implemented and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

The KNN model achieved the best F1-score in the current experiment and was saved for prediction.

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 83.33% |
| Decision Tree | 68.33% |
| Random Forest | 86.67% |
| KNN | 88.33% |
| SVM | 85.00% |

**Best Performing Model:** K-Nearest Neighbors (KNN)

## 📈 Visualizations
The project includes:
- Accuracy Comparison Graph
- Performance Comparison Graph

These visualizations help compare the performance of different algorithms.

## Project Structure

```text
heart-attack-prediction/
│
├── dataset/
│   └── processed.cleveland.data
│
├── models/
│   └── heart_model.pkl
│
├── app.py
├── train_model.py
├── visualization.py
├── accuracy_comparison.png
├── performance_comparison.png
└── .gitignore
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/mannsssiiiii/Python.git
```

### 2. Open the Project Folder

```bash
cd Python
```

Open the `heart attack prediction` project folder in VS Code.

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### 4. Train the Model

```bash
python train_model.py
```

### 5. Generate Visualizations

```bash
python visualization.py
```

### 6. Run the Web Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Web Application
The Streamlit application allows users to enter medical attributes such as age, gender, cholesterol, blood pressure, maximum heart rate and other health-related values to receive a prediction.

## Future Improvements
- Add more Machine Learning and Deep Learning algorithms.
- Improve model performance using hyperparameter tuning.
- Add more visualizations and detailed prediction insights.
- Deploy the application online.
- Improve the user interface and user experience.

## Author
**Mansi Chauhan**

GitHub: [@mannsssiiiii](https://github.com/mannsssiiiii)

---

If you find this project useful, consider giving the repository a star!
