# Machine-Learning

This is the repository of my ML learning practice with some notes in it—organized into a structured, self-contained collection of notebooks and datasets by **ML stage and algorithm type**.

---

## Repository Structure

```text
Machine_Learning/
├── 01_Data_Preprocessing/
│   ├── Feature_Encoding/
│   └── Feature_Scaling/
├── 02_Supervised_Learning/
│   ├── Regression/
│   │   ├── Linear_Regression/
│   │   └── Polynomial_Regression/
│   └── Classification/
│       └── Logistic_Regression/
├── 03_Datasets_and_Starter_Notebooks/
│   ├── Diabetes_Prediction_Datasets/
│   ├── Heart_Disease_Starter/
│   ├── Kidney_Disease_Dataset/
│   ├── Life_Expectancy_EDA/
│   └── Lung_Cancer_Dataset/
└── 04_Archive/
    └── Early_Drafts/
```

Each project folder keeps its corresponding `.csv` dataset alongside its `.ipynb` notebook so every notebook runs out-of-the-box without broken paths.

---

## Index by ML Category

### 1. Data Preprocessing (`01_Data_Preprocessing/`)
| Topic | Notebook | Dataset(s) | Techniques Covered |
| :--- | :--- | :--- | :--- |
| **Feature Encoding** | [`feature_encoding_techniques.ipynb`](01_Data_Preprocessing/Feature_Encoding/feature_encoding_techniques.ipynb) | `loan_data.csv`, `Student_Performance.csv` | `LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder` |
| **Feature Scaling & Outliers** | [`outlier_detection_and_scaling.ipynb`](01_Data_Preprocessing/Feature_Scaling/outlier_detection_and_scaling.ipynb) | `loan_data.csv` | Boxplot outlier inspection for `RobustScaler` vs `StandardScaler` |

---

### 2. Supervised Learning — Regression (`02_Supervised_Learning/Regression/`)

#### Linear Regression
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **House Price Prediction** | [`house_price_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/House_Price_Prediction/house_price_linear_regression.ipynb) | `house_price_data_100k.csv` | Simple Linear Regression, MSE & MAE evaluation |
| **Student Performance** | [`student_performance_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Student_Performance_Prediction/student_performance_linear_regression.ipynb) | `Student_Performance.csv` | Multiple Linear Regression, MSE, MAE, RMSE, $R^2$ |
| **Ceiling Fan RPM** | [`ceiling_fan_rpm_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Ceiling_Fan_RPM_Prediction/ceiling_fan_rpm_linear_regression.ipynb) | `ceiling_fan_speed_prediction.csv` | Simple Linear Regression, residual & metric comparison |
| **Heart Disease (Linear Baseline)** | [`heart_prediction_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Heart_Disease_Linear_Baseline/heart_prediction_linear_regression.ipynb) | `heart_prediction.csv` | Multiple feature correlation & Linear Regression baseline |
| **Ice Cream Sales (Linear Limitation)** | [`ice_cream_sales_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Ice_Cream_Sales_NonLinear_Limitation/ice_cream_sales_linear_regression.ipynb) | `Ice_cream selling data.csv` | Demonstrating underfitting of Linear Regression on non-linear data |
| **Ice Cream & Student EDA** | [`ice_cream_and_student_eda.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Ice_Cream_Sales_NonLinear_Limitation/ice_cream_and_student_eda.ipynb) | `Ice_cream selling data.csv` | Correlation checks and scatter plots |

#### Polynomial Regression
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Ice Cream Sales (Degree 2)** | [`ice_cream_sales_polynomial_regression.ipynb`](02_Supervised_Learning/Regression/Polynomial_Regression/Ice_Cream_Sales_Prediction/ice_cream_sales_polynomial_regression.ipynb) | `Ice_cream selling data.csv` | `PolynomialFeatures(degree=2)` + `LinearRegression`, $R^2$ evaluation |

---

### 3. Supervised Learning — Classification (`02_Supervised_Learning/Classification/`)

#### Logistic Regression
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Loan Approval Prediction** | [`loan_approval_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Loan_Approval_Prediction/loan_approval_logistic_regression.ipynb) | `loan_data.csv` | `ColumnTransformer`, `RobustScaler`, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, Confusion Matrix, Precision/Recall/F1, `classification_report`, `Pipeline` |
| **Hospital Readmission (30d)** | [`hospital_readmission_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Hospital_Readmission_Prediction/hospital_readmission_logistic_regression.ipynb) | `hospital_readmission.csv` | Mixed scaling & encoding + binary classification metrics |
| **Appointment No-Show** | [`appointment_no_show_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Appointment_No_Show_Prediction/appointment_no_show_logistic_regression.ipynb) | `appointment_no_show.csv` | Mixed scaling & encoding + confusion matrix analysis |
| **Emergency ICU Admission** | [`emergency_icu_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Emergency_ICU_Admission_Prediction/emergency_icu_logistic_regression.ipynb) | `emergency_icu_admission.csv` | Clinical triage encoding, scaling & recall/precision trade-offs |

---

### 4. Datasets & Starter Notebooks (`03_Datasets_and_Starter_Notebooks/`)
- **Life Expectancy EDA**: [`life_expectancy_eda_starter.ipynb`](03_Datasets_and_Starter_Notebooks/Life_Expectancy_EDA/life_expectancy_eda_starter.ipynb) + `life_expectancy.csv`
- **Heart Disease Starter**: [`heart_disease_classification_starter.ipynb`](03_Datasets_and_Starter_Notebooks/Heart_Disease_Starter/heart_disease_classification_starter.ipynb) + `heart-disease-data.csv`
- **Diabetes Prediction Datasets**: `diabetes.csv`, `diabetes_prediction_dataset.csv`
- **Kidney Disease Dataset**: `kidney_disease.csv`
- **Lung Cancer Dataset**: `lung_cancer.csv`, `survey lung cancer.csv`

---

### 5. Archive (`04_Archive/`)
- [`loan_approval_logistic_regression_v1_reference.ipynb`](04_Archive/Early_Drafts/loan_approval_logistic_regression_v1_reference.ipynb) — Earlier draft of the loan approval logistic regression notebook.
- [`label_encoder_scratch.ipynb`](04_Archive/Early_Drafts/label_encoder_scratch.ipynb) — Initial `LabelEncoder` import scratchpad.

---

## Tech Stack
- **Python 3**
- **pandas**, **matplotlib**
- **scikit-learn** (`LinearRegression`, `PolynomialFeatures`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`, scalers, encoders, regression & classification metrics)
- **category_encoders** (`TargetEncoder`)
