# Group 14 – Diabetes 30-Day Hospital Readmission Risk Prediction

**YEEAP Capstone Project | FUSE-AI-201: AI Model Development and Implementation | Module 6**

**Project Title:** Machine Learning-Based Prediction of 30-Day Hospital Readmission Risk for Diabetic Patients

**Group:** Group 14  
**Selected Model:** XGBoost  
**Application:** Streamlit Community Cloud  
**Backend API:** FastAPI  
**API Hosting:** Render  
**Source Control:** GitHub  

---

## 1. Project Overview

Group 14 developed an educational machine-learning application to estimate the likelihood that an eligible hospital encounter involving a patient with diabetes will have a recorded readmission within 30 days.

The project uses the public **Diabetes 130-US Hospitals for Years 1999–2008** dataset. It demonstrates the machine-learning development lifecycle, including data preparation, model development, evaluation, experiment tracking, API development, containerization, deployment, monitoring, drift analysis, retraining evaluation, and model governance.

The project provides an end-to-end demonstration of how a trained machine-learning model can be integrated into a web application and exposed through an authenticated REST API.

**Important responsible-use statement:** This application is an educational prototype. It has not been clinically validated and must not be used for patient-care decisions, diagnosis, treatment, discharge decisions, or healthcare resource allocation.

---

## 2. Project Information

| Item | Details |
|---|---|
| Group | Group 14 |
| Course | FUSE-AI-201 |
| Programme | YEEAP |
| Project domain | Healthcare |
| Dataset | Diabetes 130-US Hospitals (1999–2008) |
| Machine-learning task | Binary classification |
| Selected model | XGBoost |
| Input features | 43 |
| Numeric features | 10 |
| Categorical features | 33 |
| Frontend | Streamlit |
| Backend framework | FastAPI |
| Containerization | Docker |
| Backend deployment | Render |
| Frontend deployment | Streamlit Community Cloud |
| Experiment tracking | MLflow |

---

## 3. Group Members

1. Abraham Gebremedhin Kebedow
2. Eyob Tekaligne Koricha
3. Frehiwot Tsegazeab Kidane
4. Gebreyesus Gebrerufael Kidanu
5. Geremew Dessalegn Kersie
6. Muna Abdulsemed Kedir
7. Yohannes Kebede

---

## 4. Prediction Target

The project uses the original `readmitted` column to construct a binary classification target.

| Class | Original dataset value | Meaning |
|---|---|---|
| 1 | `<30` | Recorded readmission within 30 days |
| 0 | `>30` or `NO` | No recorded readmission within 30 days |

Class 0 does not mean that a patient was never readmitted. It means that the encounter was not labelled as a readmission within 30 days in the dataset.

The model estimates the probability of a recorded 30-day readmission for an eligible diabetic hospital encounter.

---

## 5. Dataset and Data Preparation

The project uses the public Diabetes 130-US Hospitals dataset, containing:

- 101,766 hospital encounters.
- 71,518 patients.
- 130 US hospitals.
- Historical records from 1999 to 2008.

The modelling dataset contains **99,343 encounters** after the specified discharge-disposition exclusions.

Data preparation included:

- Data quality inspection and cleaning.
- Missing-value and categorical-value handling.
- Exclusion of specified discharge-disposition records.
- Removal of identifiers from model predictors.
- Patient-level grouping during data partitioning to reduce data leakage.
- Preparation of numerical and categorical features for model training.
- Separation of training, validation, and testing data.

The dataset is historical and US-based. Its results do not establish generalizability to Ethiopian hospitals, other healthcare systems, or current clinical practice.

---

## 6. Machine-Learning Model

Group 14 selected an **XGBoost classification pipeline** for the final application.

The pipeline includes:

1. Data preprocessing using a Scikit-learn `ColumnTransformer`.
2. Numerical feature processing.
3. Categorical feature processing.
4. XGBoost classification.
5. Probability estimation.
6. Classification using a selected decision threshold.

### Model configuration

| Item | Value |
|---|---|
| Model | XGBoost |
| Model version | 1 |
| Input features | 43 |
| Numeric features | 10 |
| Categorical features | 33 |
| Transformed features | 2,383 |
| Selected threshold | Approximately 0.5575 |

### Model artifacts

- Model pipeline: `models/readmission_pipeline.joblib`
- Input schema: `models/input_schema.json`
- Feature importance: `streamlit/feature_importance.csv`

The Streamlit frontend does not load or execute the model locally. Prediction requests are sent to the deployed FastAPI service, where the model is loaded and used for inference.

---

## 7. Final Model Evaluation Results

The selected model was evaluated using a held-out test dataset.

### Final test metrics

| Metric | Result |
|---|---:|
| Accuracy | 75.83% |
| Precision | 19.08% |
| Recall | 35.18% |
| F1-score | 24.74% |
| ROC-AUC | 63.98% |
| PR-AUC | 19.02% |
| Brier score | 0.2235 |
| Top-20% recall | 34.17% |

The test set contained:

- 14,849 encounters.
- 1,677 positive cases.

### Interpretation

The results indicate that the model identifies some encounters associated with recorded 30-day readmission, but its predictive performance and probability calibration remain limited.

Precision and recall are relatively low. The model should therefore not be interpreted as a clinically reliable screening or decision-making system.

The proposed performance targets were not all achieved. The results are reported transparently rather than presenting the model as clinically reliable.

---

## 8. Application and Deployment

The project uses a two-part architecture:

**Streamlit frontend → authenticated FastAPI REST API → deployed XGBoost prediction service**

### 8.1 Streamlit Application

The Streamlit dashboard provides an interactive interface for exploring the project and demonstrating predictions.

**Live application:**

https://diabetes-readmission-prediction-app.streamlit.app/

**Streamlit Community Cloud:**

https://share.streamlit.io/

The deployed application includes six main sections:

1. **Home**
   - Project overview.
   - API health status.
   - Model-loading status.
   - Input feature count.
   - Decision threshold.

2. **Individual Prediction**
   - Input form for all 43 model features.
   - Numeric and categorical input controls.
   - API-based prediction.
   - Readmission probability and predicted classification.
   - Model version and threshold information.

3. **Batch Prediction**
   - CSV upload.
   - Blank CSV template download.
   - Input-column validation.
   - Batch prediction through the API.
   - Prediction results displayed in a table.
   - Downloadable prediction results.

4. **Model Performance**
   - Final evaluation metrics.
   - Performance visualization.
   - Interpretation of model limitations.

5. **Feature Importance**
   - Feature-importance scores from the trained XGBoost pipeline.
   - Ranked top-20 features.
   - Horizontal bar chart sorted from highest to lowest importance.
   - Downloadable complete feature-importance CSV containing 2,383 transformed features.

6. **About Project**
   - Project information.
   - Group details.
   - Model architecture.
   - Prediction target and class meanings.
   - Decision threshold.
   - API endpoints.
   - Responsible-use limitations.

The Streamlit application communicates with FastAPI for individual and batch predictions. Model performance metrics and feature-importance information are presented from saved project evaluation artifacts.

### 8.2 GitHub Repository

**Repository:**

https://github.com/gebreyesus21/group14-diabetes-readmission-api

The repository contains the FastAPI backend, model artifacts, Streamlit frontend, and deployment configuration.

The repository is private. Access is controlled through GitHub permissions and the connected deployment services.

### 8.3 FastAPI Prediction Service

The prediction API is deployed on Render.

**API base URL:**

https://group14-diabetes-readmission-api.onrender.com

**Available endpoints:**

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health and model status |
| POST | `/predict` | Individual prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/docs` | Interactive API documentation |

The API provides:

- Individual and batch prediction endpoints.
- Input validation.
- Model-loading status.
- Health checks.
- API-key authentication for prediction requests.
- Prediction-service monitoring and logging.

### 8.4 API Security

The prediction API uses an `X-API-Key` request header for authenticated prediction requests.

API credentials must be stored securely as environment variables or deployment secrets.

They must never be committed to GitHub, included in source code, or exposed in README files, screenshots, or demonstration videos.

The Streamlit frontend reads its API configuration from Streamlit Cloud Secrets or environment variables.

Example Streamlit Secrets configuration:

```toml
API_BASE_URL = "https://group14-diabetes-readmission-api.onrender.com"
API_KEY = "YOUR_NEW_API_KEY"
```

The example is a configuration template. Replace the placeholder with the securely configured key. Never publish the actual key.

### 8.5 Docker Containerization

Docker was used to package the API and its model dependencies into a reproducible container.

The repository includes:

- `Dockerfile`
- `docker-compose.yml`
- Root-level `requirements.txt`

The containerized API can be built and tested in a compatible Docker environment.

---

## 9. Module 6 Implementation

The project demonstrates the following Module 6 implementation activities.

| Module | Implementation |
|---|---|
| 6.1 | MLflow experiment tracking and model registry |
| 6.2 | FastAPI REST prediction service |
| 6.3 | Docker containerization |
| 6.4 | GitHub source control and Render deployment |
| 6.5 | Streamlit application integration |
| 6.6 | Prediction-service monitoring and logging |
| 6.7 | Data and model drift analysis |
| 6.8 | Controlled retraining evaluation |
| 6.9 | Model versioning and governance documentation |
| 6.10 | Final presentation and project retrospective preparation |

### 9.1 MLflow Experiment Tracking and Registry

MLflow was used to demonstrate experiment tracking and model management.

The experiment was organized under:

`Group14_Diabetes_Readmission`

The workflow included experiment logging, model evaluation, artifact tracking, and model-version management.

### 9.2 Monitoring

The API records operational information such as:

- Request identifiers.
- Timestamps.
- Processing latency.
- Prediction counts.
- Model version.
- HTTP status.

Raw patient input features are not intentionally written to application monitoring logs.

### 9.3 Drift Detection

The project compares reference training data with held-out test data using statistical drift indicators.

The drift analysis is an offline demonstration. It does not establish continuous monitoring or prove temporal production drift.

### 9.4 Retraining Evaluation

A candidate retraining experiment was conducted and evaluated against the existing model.

The candidate was not approved for promotion because its validation results were worse across the reported evaluation metrics.

The existing champion model, Version 1, remained unchanged.

### 9.5 Model Governance

The project includes governance documentation covering:

- Model card.
- Model version history.
- Audit-trail policy.
- Fairness and bias policy.
- Incident response policy.
- Model retirement policy.

Subgroup fairness assessment remains outstanding.

---

## 10. Repository Structure

The deployed GitHub repository is organized as follows:

```text
group14-diabetes-readmission-api/
│
├── app/
│   └── FastAPI backend source files
│
├── models/
│   ├── readmission_pipeline.joblib
│   └── input_schema.json
│
├── streamlit/
│   ├── app.py
│   ├── input_schema.json
│   ├── feature_importance.csv
│   └── requirements.txt
│
├── documentation/
│   └── Project and deployment documentation
│
├── evidence/
│   └── Implementation and testing evidence
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

The final academic submission portfolio is maintained separately in the Group 14 project folder.

Its organization includes:

```text
Group14_Module6_Final_Assignment_Submission/
│
├── A_Project_Portfolio/
│   ├── models/
│   ├── application/
│   ├── evaluation/
│   ├── documentation/
│   ├── screenshots/
│   ├── evidence/
│   └── README.md
│
├── B_Capstone_Video/
│
├── C_Written_Retrospective/
│
└── D_Simulated_Data_Statement/
```

The academic portfolio contains the relevant model artifacts, evaluation outputs, reports, and implementation evidence. The deployed GitHub repository maintains the application source and deployment files.

---

## 11. Installation and Local Setup

### 11.1 Requirements

- Python 3.10 or later, subject to package compatibility.
- pip.
- Git (optional).
- Docker (optional, for container testing).
- Access to the deployed FastAPI service.
- A valid API key for authenticated prediction requests.

### 11.2 Clone the Repository

```bash
git clone https://github.com/gebreyesus21/group14-diabetes-readmission-api.git

cd group14-diabetes-readmission-api
```

### 11.3 Install Streamlit Dependencies

```bash
pip install -r streamlit/requirements.txt
```

### 11.4 Configure the API Connection

Set the API configuration through environment variables or Streamlit Secrets.

Example environment variables:

```bash
API_BASE_URL=https://group14-diabetes-readmission-api.onrender.com
API_KEY=YOUR_NEW_API_KEY
```

Do not place actual API credentials in source code or public files.

### 11.5 Run the Streamlit Application

From the repository root:

```bash
streamlit run streamlit/app.py
```

The terminal will provide a local browser address.

### 11.6 Run the FastAPI Service Locally

The FastAPI service can also be run locally using the project's backend configuration and installed dependencies.

For example, where the backend entry point is `app.main:app`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The exact command should match the backend entry point and configuration in the repository.

---

## 12. Testing and Verification

The project includes verification of the following areas:

- API health and model-loading status.
- Individual prediction requests.
- Batch prediction requests.
- Missing and invalid input handling.
- API-key authentication.
- Docker container configuration and health.
- Streamlit integration with the deployed API.
- MLflow experiment tracking and model registration.
- Prediction-service monitoring log generation.
- Offline drift analysis.
- Candidate retraining evaluation.
- Model governance documentation.
- Model artifact and input-schema checks.

The deployed Streamlit dashboard was tested for:

| Dashboard section | Verification |
|---|---|
| Home | API health and model status displayed |
| Individual Prediction | All 43 input features displayed and prediction submitted |
| Batch Prediction | CSV upload and batch predictions completed |
| Model Performance | Evaluation metrics displayed |
| Feature Importance | Ranked features and correctly ordered chart displayed |
| About Project | Project details, architecture, and limitations displayed |

Testing used benchmark or synthetic, non-identifiable demonstration inputs where appropriate. Synthetic demonstration inputs were not used to train or evaluate the final model.

---

## 13. Limitations and Responsible Use

The project has important limitations:

1. The dataset covers historical US hospital encounters from 1999–2008.
2. The model has not been clinically validated.
3. Predictive performance and probability calibration are limited.
4. Subgroup fairness assessment has not yet been completed.
5. Offline drift analysis does not establish real-world temporal stability.
6. Continuous production monitoring and scheduled automatic retraining are not implemented.
7. The results cannot be assumed to generalize to Ethiopian hospitals or other healthcare systems.
8. The model's probability estimates and classifications are not clinical diagnoses or treatment recommendations.

**This application is an educational prototype only.**

It must not be used to diagnose patients, determine treatment, make discharge decisions, or allocate healthcare resources.

Any future use with local hospital data would require institutional authorization, ethics and privacy review, external validation, security safeguards, and appropriate clinical governance.

---

## 14. Future Improvements

Possible future work includes:

- External validation using more recent and geographically diverse data.
- Probability calibration and further model improvement.
- Subgroup fairness and bias assessment.
- More comprehensive model explainability.
- Durable monitoring storage and operational alerting.
- Testing automated retraining with newly labelled data.
- Improved application availability and operational resilience.
- Security and governance review before any real-world use.
- Evaluation with appropriately authorized and representative healthcare data.

---

## 15. Project Conclusion

Group 14 has developed an end-to-end educational machine-learning prototype for estimating recorded 30-day hospital readmission risk among diabetic hospital encounters.

The project demonstrates the practical application of the AI development and deployment lifecycle, including:

- Data preparation and model development.
- Model evaluation and feature-importance analysis.
- MLflow experiment tracking and model registry.
- FastAPI REST API development.
- Docker containerization.
- GitHub source control.
- Render backend deployment.
- Streamlit Community Cloud frontend deployment.
- Monitoring and drift analysis.
- Retraining evaluation.
- Model versioning and governance documentation.

The completed application provides an interactive demonstration of individual and batch predictions, model performance, and feature importance.

The project also documents its limitations, outstanding fairness assessment, and responsible-use requirements.

**Project Status:** Module 6 implementation and portfolio prepared. The capstone video must be recorded and added to the submission package before final submission.

---

**Group 14 | YEEAP | FUSE-AI-201**

**Educational Prototype Only – Not for Clinical Decision-Making**
