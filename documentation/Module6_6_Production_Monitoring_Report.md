# Module 6.6 — Production Monitoring Implementation Report

## Project Information

**Project:** Machine Learning-Based Prediction of 30-Day Hospital Readmission Risk for Diabetic Patients
**Group:** Group 14
**Course:** FUSE-AI-201 — AI Development and Implementation
**Programme:** YEEAP
**Module:** 6.6 — Production Monitoring
**Verification date:** 7 December 2026

## 1. Introduction

This module implements a basic monitoring layer for the Group 14 diabetes readmission prediction REST API. The purpose is to record API request activity, measure response latency, monitor prediction activity, and associate events with the deployed model version.

The implementation is an educational monitoring prototype. It does not constitute a clinically validated monitoring or decision-support system.

## 2. Monitoring Architecture

The monitoring implementation is integrated into the FastAPI application and uses structured JSON events.

### 2.1 API Request Monitoring

A custom FastAPI middleware records:
- Unique request ID.
- UTC request timestamp.
- HTTP method and endpoint.
- HTTP response status code.
- Request processing latency in milliseconds.
- Model name and model version.

The middleware also returns the request ID in the `X-Request-ID` response header.

### 2.2 Prediction Monitoring

Successful individual and batch predictions generate aggregate monitoring events containing:
- Request ID and UTC timestamp.
- Prediction endpoint.
- Number of records processed.
- Number of predicted positive and negative classes.
- Mean, minimum, and maximum predicted probabilities.
- Model name and model version.
- Classification threshold.

The implementation deliberately does not log individual patient input features or raw request bodies.

### 2.3 Logging Destinations

The application uses:
- A rotating JSON Lines file at `/app/logs/prediction_monitoring.jsonl`.
- A console logging handler for Docker output and cloud service log collection.

The rotating file handler is configured with a 5 MB maximum file size and three backup files.

## 3. Verification Environment

Monitoring was tested using the local Docker image:

`group14-diabetes-readmission-api:1.3`

The container was named:

`group14-readmission-monitoring-test`

The API used the registered XGBoost model, version 1, with 43 expected input features and the established classification threshold of approximately 0.5575.

Tests used synthetic demonstration records.

## 4. Individual Prediction Test

The authenticated `/predict` endpoint returned HTTP 200.

| Monitoring field | Observed result |
|---|---:|
| Records processed | 1 |
| Predicted positive | 0 |
| Predicted negative | 1 |
| Mean probability | 0.517483 |
| Request latency | 1,460.834 ms |
| Model version | 1 |

The prediction event and corresponding API request event were both found in the JSONL log. Their matching request IDs confirmed event correlation.

## 5. Batch Prediction Test

The authenticated `/predict/batch` endpoint returned HTTP 200.

| Monitoring field | Observed result |
|---|---:|
| Records processed | 2 |
| Predicted positive | 0 |
| Predicted negative | 2 |
| Mean probability | 0.517483 |
| Request latency | 46.328 ms |
| Model version | 1 |

Both the aggregate prediction event and the corresponding API request event were verified in the JSONL file.

## 6. Verification Results

The following checks passed:

- Python syntax validation.
- Git whitespace validation.
- Individual prediction monitoring.
- Batch prediction monitoring.
- Request event logging.
- Prediction event logging.
- JSONL file logging.
- Docker console logging.
- Correlation of prediction and request events using request IDs.
- Recording of UTC timestamps, response status codes, and request latency.
- Recording of model version and aggregate probability statistics.

The evidence is stored in:

`evidence/6.6_monitoring/monitoring_verification_evidence.json`

## 7. Privacy and Security Considerations

The monitoring implementation records aggregate prediction statistics rather than individual input features. Prediction endpoints continue to require API-key authentication.

Synthetic records were used for verification. Real patient information must not be submitted to this educational demonstration application.

API credentials must remain in environment variables or approved secret-management facilities and must never be written to source code or monitoring logs.

## 8. Limitations

This implementation provides basic application and prediction monitoring. It does not yet provide:
- Automated alerting or incident notifications.
- Data drift or concept drift detection.
- Automated performance evaluation against newly available outcome labels.
- Automated retraining or model promotion.
- Durable centralized log storage.

The local JSONL file is useful for Docker verification. Cloud container filesystems, including typical Render service filesystems, may be ephemeral. Console logs can be collected by the hosting platform, but long-term retention requires an appropriate external logging solution.

The recorded latency values are observations from these particular test requests, not guaranteed service-level performance measurements.

## 9. Conclusion

Module 6.6 established a basic monitoring foundation for the Group 14 prediction API. Individual and batch prediction requests were successfully tested, and both request-level and prediction-level monitoring events were verified in the JSONL file and Docker console output.

The implementation records request IDs, timestamps, status codes, latency, prediction aggregates, and model version while avoiding the logging of raw patient input features.

The system remains an educational prototype and must not be used for clinical diagnosis, treatment, discharge, or other patient-care decisions.
