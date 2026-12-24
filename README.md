# Machine-Learning

A structured, self-contained collection of Machine Learning notebooks and datasets organized by **ML stage, learning paradigm, and algorithm type**—ready for browsing, learning, and pushing to GitHub.

---

## Repository Structure

```text
Machine Learning Spiders 2026/
├── 01_Data_Preprocessing/
│   ├── Feature_Encoding/
│   └── Feature_Scaling/
├── 02_Supervised_Learning/
│   ├── Regression/
│   │   ├── Linear_Regression/
│   │   ├── Polynomial_Regression/
│   │   ├── Random_Forest_Regressor/
│   │   └── XGBoost_Regressor/
│   └── Classification/
│       ├── Logistic_Regression/
│       ├── KNN/
│       ├── Decision_Tree/
│       ├── SVM/
│       ├── Random_Forest_Classifier/
│       └── XGBoost_Classifier/
├── 03_Unsupervised_Learning/
│   ├── Dimensionality_Reduction/
│   │   └── PCA/
│   └── Anomaly_Detection/
│       └── Isolation_Forest/
├── 04_NLP_and_LLMs/
│   ├── Spam_Classification/
│   └── Gemini_LLM/
├── 05_Datasets_and_Starter_Notebooks/
│   ├── Diabetes_Prediction_Datasets/
│   ├── Heart_Disease_Starter/
│   ├── Kidney_Disease_Dataset/
│   ├── Life_Expectancy_EDA/
│   └── Lung_Cancer_Dataset/
└── 06_Archive/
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
| **Ice Cream Sales (Linear Limitation)** | [`ice_cream_sales_linear_regression.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Ice_Cream_Sales_NonLinear_Limitation/ice_cream_sales_linear_regression.ipynb) | `Ice_cream selling data.csv` | Demonstrating underfitting on non-linear data |
| **Ice Cream & Student EDA** | [`ice_cream_and_student_eda.ipynb`](02_Supervised_Learning/Regression/Linear_Regression/Ice_Cream_Sales_NonLinear_Limitation/ice_cream_and_student_eda.ipynb) | `Ice_cream selling data.csv` | Correlation checks and scatter plots |

#### Polynomial Regression
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Ice Cream Sales (Degree 2)** | [`ice_cream_sales_polynomial_regression.ipynb`](02_Supervised_Learning/Regression/Polynomial_Regression/Ice_Cream_Sales_Prediction/ice_cream_sales_polynomial_regression.ipynb) | `Ice_cream selling data.csv` | `PolynomialFeatures(degree=2)` + `LinearRegression`, $R^2$ evaluation |

#### Random Forest Regressor
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Housing Price Prediction** | [`housing_price_random_forest_regressor.ipynb`](02_Supervised_Learning/Regression/Random_Forest_Regressor/Housing_Price_Prediction/housing_price_random_forest_regressor.ipynb) | `housing_regressor.csv` | `ColumnTransformer` + `RandomForestRegressor` pipeline |
| **Insurance Cost Prediction** | [`insurance_cost_random_forest_regressor.ipynb`](02_Supervised_Learning/Regression/Random_Forest_Regressor/Insurance_Cost_Prediction/insurance_cost_random_forest_regressor.ipynb) | `insurance_regressor.csv` | Medical charges regression with `RandomForestRegressor` |

#### XGBoost Regressor
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Bike Sharing Demand** | [`bike_sharing_demand_xgboost_regressor.ipynb`](02_Supervised_Learning/Regression/XGBoost_Regressor/Bike_Sharing_Demand_Prediction/bike_sharing_demand_xgboost_regressor.ipynb) | `bike_sharing.csv` | `XGBRegressor`, $R^2$, MAE & RMSE evaluation |
| **Diamond Price Prediction** | [`diamond_price_xgboost_regressor.ipynb`](02_Supervised_Learning/Regression/XGBoost_Regressor/Diamond_Price_Prediction/diamond_price_xgboost_regressor.ipynb) | `diamonds.csv` | `XGBRegressor` on categorical + numeric diamond features |

---

### 3. Supervised Learning — Classification (`02_Supervised_Learning/Classification/`)

#### Logistic Regression
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Loan Approval Prediction** | [`loan_approval_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Loan_Approval_Prediction/loan_approval_logistic_regression.ipynb) | `loan_data.csv` | `ColumnTransformer`, `RobustScaler`, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, `Pipeline` |
| **Breast Cancer Prediction** | [`breast_cancer_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Breast_Cancer_Prediction/breast_cancer_logistic_regression.ipynb) | `cancer_data.csv` | Scaling + `LogisticRegression` pipeline on diagnostic features |
| **Hospital Readmission (30d)** | [`hospital_readmission_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Hospital_Readmission_Prediction/hospital_readmission_logistic_regression.ipynb) | `hospital_readmission.csv` | Mixed scaling & encoding + binary classification metrics |
| **Appointment No-Show** | [`appointment_no_show_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Appointment_No_Show_Prediction/appointment_no_show_logistic_regression.ipynb) | `appointment_no_show.csv` | Mixed scaling & encoding + confusion matrix analysis |
| **Emergency ICU Admission** | [`emergency_icu_logistic_regression.ipynb`](02_Supervised_Learning/Classification/Logistic_Regression/Emergency_ICU_Admission_Prediction/emergency_icu_logistic_regression.ipynb) | `emergency_icu_admission.csv` | Clinical triage encoding, scaling & recall/precision trade-offs |

#### K-Nearest Neighbors (KNN)
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Heart Disease Prediction** | [`heart_disease_knn.ipynb`](02_Supervised_Learning/Classification/KNN/Heart_Disease_Prediction/heart_disease_knn.ipynb) | `heart_disease.csv` | `KNeighborsClassifier` + `GridSearchCV` tuning |

#### Decision Tree
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Loan Approval Prediction** | [`loan_approval_decision_tree.ipynb`](02_Supervised_Learning/Classification/Decision_Tree/Loan_Approval_Prediction/loan_approval_decision_tree.ipynb) | `loan_data.csv` | `DecisionTreeClassifier` + `ColumnTransformer` pipeline |

#### Support Vector Machine (SVM)
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Loan Approval Prediction** | [`loan_approval_svc.ipynb`](02_Supervised_Learning/Classification/SVM/Loan_Approval_Prediction/loan_approval_svc.ipynb) | `loan_data.csv` | `SVC(kernel='rbf', class_weight='balanced')` + `GridSearchCV` |

#### Random Forest Classifier (Bagging)
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Customer Churn Prediction** | [`customer_churn_random_forest.ipynb`](02_Supervised_Learning/Classification/Random_Forest_Classifier/Customer_Churn_Prediction/customer_churn_random_forest.ipynb) | `customer_churn.csv` | `RandomForestClassifier` pipeline on Telco churn data |
| **Heart Disease Prediction** | [`heart_disease_random_forest.ipynb`](02_Supervised_Learning/Classification/Random_Forest_Classifier/Heart_Disease_Prediction/heart_disease_random_forest.ipynb) | `heart_disease.csv` | `RandomForestClassifier` with evaluation metrics |
| **Loan Approval (Bagging)** | [`loan_approval_bagging_random_forest.ipynb`](02_Supervised_Learning/Classification/Random_Forest_Classifier/Loan_Approval_Prediction/loan_approval_bagging_random_forest.ipynb) | `loan_data.csv` | Bagging / `RandomForestClassifier` baseline on loan data |

#### XGBoost Classifier (Boosting)
| Project | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **Adult Income Prediction** | [`adult_income_xgboost_classifier.ipynb`](02_Supervised_Learning/Classification/XGBoost_Classifier/Adult_Income_Prediction/adult_income_xgboost_classifier.ipynb) | `adult_income.csv` | `XGBClassifier` + `GridSearchCV` with `enable_categorical=True` |
| **Breast Cancer Prediction** | [`breast_cancer_xgboost_classifier.ipynb`](02_Supervised_Learning/Classification/XGBoost_Classifier/Breast_Cancer_Prediction/breast_cancer_xgboost_classifier.ipynb) | `cancer_data.csv` | Binary diagnosis classification with `XGBClassifier` |
| **Heart Disease Prediction** | [`heart_disease_xgboost_classifier.ipynb`](02_Supervised_Learning/Classification/XGBoost_Classifier/Heart_Disease_Prediction/heart_disease_xgboost_classifier.ipynb) | `heart_disease.csv` | `XGBClassifier` on heart disease dataset |
| **Loan Approval Prediction** | [`loan_approval_xgboost_classifier.ipynb`](02_Supervised_Learning/Classification/XGBoost_Classifier/Loan_Approval_Prediction/loan_approval_xgboost_classifier.ipynb) | `loan_data.csv` | Boosting pipeline on loan approval data |

---

### 4. Unsupervised Learning (`03_Unsupervised_Learning/`)
| Topic | Notebook | Dataset | Key Focus |
| :--- | :--- | :--- | :--- |
| **PCA + XGBoost** | [`pca_with_xgboost.ipynb`](03_Unsupervised_Learning/Dimensionality_Reduction/PCA/pca_with_xgboost.ipynb) | Synthetic (`make_classification`) | `PCA(n_components=2)` visualization & `PCA(0.95)` pipeline |
| **Credit Card Anomaly Detection** | [`credit_card_isolation_forest.ipynb`](03_Unsupervised_Learning/Anomaly_Detection/Isolation_Forest/credit_card_isolation_forest.ipynb) | `creditcard.csv` *(gitignored)* | `PCA(0.95)` + `IsolationForest` fraud detection |

> **Note:** `creditcard.csv` (~151 MB) and `creditcard.csv.zip` (~69 MB) are kept locally and excluded via `.gitignore` to stay within GitHub's 100 MB file size limit.

---

### 5. NLP & LLMs (`04_NLP_and_LLMs/`)
| Topic | Notebook | Artifacts | Key Focus |
| :--- | :--- | :--- | :--- |
| **Spam Classification (Naive Bayes)** | [`spam_classification_naive_bayes.ipynb`](04_NLP_and_LLMs/Spam_Classification/spam_classification_naive_bayes.ipynb) | `spam.csv` | `CountVectorizer`, `TfidfVectorizer`, `MultinomialNB` |
| **Gemini LLM Basics** | [`gemini_llm_basics.ipynb`](04_NLP_and_LLMs/Gemini_LLM/gemini_llm_basics.ipynb) | — | Calling Gemini via `langchain-google-genai` (`GOOGLE_API_KEY`) |
| **Spam Classifier + LLM** | [`spam_classifier_with_llm.ipynb`](04_NLP_and_LLMs/Gemini_LLM/spam_classifier_with_llm.ipynb) | `spam.csv`, `model.pkl` | `MultinomialNB` pipeline saved with `joblib` + Gemini LLM |
| **Test Saved Spam Model** | [`test_saved_spam_model.ipynb`](04_NLP_and_LLMs/Gemini_LLM/test_saved_spam_model.ipynb) | `model.pkl` | Loading and testing the serialized `joblib` pipeline |

> **Security:** LLM notebooks read `GOOGLE_API_KEY` from the environment (`os.getenv('GOOGLE_API_KEY')`). Never commit real API keys.

---

### 6. Datasets & Starter Notebooks (`05_Datasets_and_Starter_Notebooks/`)
- **Life Expectancy EDA**: [`life_expectancy_eda_starter.ipynb`](05_Datasets_and_Starter_Notebooks/Life_Expectancy_EDA/life_expectancy_eda_starter.ipynb) + `life_expectancy.csv`
- **Heart Disease Starter**: [`heart_disease_classification_starter.ipynb`](05_Datasets_and_Starter_Notebooks/Heart_Disease_Starter/heart_disease_classification_starter.ipynb) + `heart-disease-data.csv`
- **Diabetes Prediction Datasets**: `diabetes.csv`, `diabetes_prediction_dataset.csv`
- **Kidney Disease Dataset**: `kidney_disease.csv`
- **Lung Cancer Dataset**: `lung_cancer.csv`, `survey lung cancer.csv`

---

### 7. Archive (`06_Archive/`)
- [`loan_approval_logistic_regression_v1_reference.ipynb`](06_Archive/Early_Drafts/loan_approval_logistic_regression_v1_reference.ipynb) — Earlier draft of the loan approval logistic regression notebook.
- [`label_encoder_scratch.ipynb`](06_Archive/Early_Drafts/label_encoder_scratch.ipynb) — Initial `LabelEncoder` import scratchpad.

---

## Tech Stack
- **Python 3**
- **pandas**, **numpy**, **matplotlib**
- **scikit-learn** (Preprocessing, Linear/Polynomial/Logistic Regression, KNN, Decision Tree, SVM, Random Forest, PCA, Isolation Forest, Naive Bayes, Pipelines, GridSearchCV)
- **xgboost** (`XGBClassifier`, `XGBRegressor`)
- **category_encoders** (`TargetEncoder`)
- **joblib** (model serialization)
- **langchain-google-genai** (Gemini LLM integration)
