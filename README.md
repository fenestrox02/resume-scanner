# Resume Scanner

Resume Scanner is an end-to-end AI-powered Applicant Tracking System (ATS). It combines three independently trained ML pipelines — resume category classification, resume–JD fit matching, and ATS score prediction — with an LLM that reviews the result and writes recruiter-style feedback: matched and missing keywords, and prioritized, actionable recommendations. Job seekers get a clear read on how their resume stacks up against a specific job description; recruiters get a bulk-screening mode that ranks a batch of candidates and exports a shortlist to CSV.

## Features

* Resume Category Classification
* Resume–JD Fit Prediction
* ATS Score Prediction (0–100)
* AI-generated Resume Feedback
* Keyword Match Analysis
* Bulk Resume Screening
* Candidate Ranking & CSV Export

## Tech Stack

* Python
* Flask
* Scikit-Learn
* Sentence Transformers
* OpenRouter (Gemma)
* HTML/CSS/JavaScript

## Models

| Task                  | Model                     |
| --------------------- | ------------------------- |
| Resume Classification | LinearSVC + TF-IDF + BERT |
| Resume–JD Matching    | LinearSVC + TF-IDF        |
| ATS Score Prediction  | Ridge Regression          |

## Run Locally

```
pip install flask flask-cors scikit-learn sentence-transformers pymupdf python-docx openai numpy scipy joblib

python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Author

Khánh Nguyễn
Business Administration, Korea University
