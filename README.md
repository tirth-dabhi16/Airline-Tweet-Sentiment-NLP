# ✈️ Airline Tweet Sentiment Intelligence System

<p align="center">
  <b>An End-to-End Natural Language Processing (NLP) Project with Streamlit, FastAPI & Docker</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/NLP-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
</p>

---

## 🌐 Live Demo

**Try the deployed application:**

🚀 [Airline Tweet Sentiment Analysis – Streamlit Community Cloud](https://airline-tweet-sentiment-nlp-izqczwhmlozd6nohge3vcl.streamlit.app/)

**Docker Hub Repository:**

🐳 [Airline Tweet Sentiment API – Docker Hub](https://hub.docker.com/repository/docker/tirthdabhi/airline-tweet-sentiment-api/general)

---
## 📌 Overview

Airline Tweet Sentiment Analysis is a Natural Language Processing (NLP) project that analyzes customer opinions about different airlines through tweets.

The project classifies tweets into three sentiment categories:

- **Negative** 😠
- **Neutral** 😐
- **Positive** 😊

The main objective is to understand customer satisfaction and identify negative feedback using Machine Learning and NLP techniques.

This project includes data cleaning, Exploratory Data Analysis (EDA), text preprocessing, feature extraction, model training, hyperparameter tuning, and model evaluation.

Additionally, a Streamlit application provides an interactive interface for sentiment prediction, while FastAPI exposes the trained model through a REST API. The API is containerized using Docker and published on Docker Hub.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA) on airline tweets.
- Understand customer sentiment distribution.
- Clean and preprocess textual data.
- Perform tokenization and text normalization.
- Apply stemming and lemmatization.
- Convert text into numerical features using TF-IDF.
- Train and compare multiple Machine Learning models.
- Optimize model parameters using GridSearchCV.
- Evaluate model performance using classification metrics.
- Visualize model performance using a confusion matrix.
- Build an interactive Streamlit application.
- Develop a REST API using FastAPI.
- Containerize the API using Docker.

## 📂 Dataset Information

**Dataset:** Tweets.csv

The original dataset contains:

- Total Records: 14,640
- Total Features: 15
- Target Column: `airline_sentiment`
- Text Column: `text`

For sentiment classification, the following two columns were selected:

- `text`
- `airline_sentiment`

After removing duplicate tweets, the dataset contains **14,427 records**.

## ⚙️ NLP & Machine Learning Workflow

```text
Dataset Collection
        |
Data Cleaning
        |
Exploratory Data Analysis (EDA)
        |
Text Preprocessing
        |
Tokenization
        |
Stopword Removal
        |
Stemming & Lemmatization
        |
TF-IDF Feature Extraction
        |
Train-Test Split
        |
Model Training
        |
Model Comparison
        |
Hyperparameter Tuning
        |
Final Model Selection
        |
Model Evaluation
        |
Model Serialization (Joblib)
        |
   +--------------------+
   |                    |
Streamlit App       FastAPI App
                         |
                       Docker
                         |
                      Docker Hub
```

## 📊 Exploratory Data Analysis (EDA)

EDA was performed to understand the distribution and characteristics of airline tweets.

Key analysis includes:

- Sentiment distribution.
- Tweet length distribution.
- Most frequently used words.
- Positive, negative and neutral word clouds.
- Visualization of customer feedback patterns.

### Sentiment Distribution

| Sentiment | Records | Percentage |
|---|---:|---:|
| Negative | 9,080 | 62.94% |
| Neutral | 3,057 | 21.19% |
| Positive | 2,290 | 15.87% |
| **Total** | **14,427** | **100%** |

### WordCloud Analysis

WordCloud visualization was used to identify frequently occurring words in airline customer feedback.

Separate WordClouds were generated for positive, neutral and negative tweets.

## 🧹 Text Preprocessing

Text preprocessing helps convert raw tweets into a cleaner format suitable for NLP tasks.

The notebook includes the following preprocessing steps:

- Converting text into lowercase.
- Removing URLs.
- Removing user mentions.
- Removing hashtag symbols.
- Removing special characters and numbers.
- Removing unnecessary spaces.
- Tokenization.
- Stopword removal.
- Stemming using PorterStemmer.
- Lemmatization using WordNetLemmatizer.

**Note:** The final model pipeline applies the `clean_text` function before TF-IDF vectorization. The separately generated stopword-removed, stemmed and lemmatized text columns are used for preprocessing exploration and are not directly used as the final model's input.

## 🤖 Model Development

Three Machine Learning classification algorithms were trained and compared.

### Models Evaluated

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (Linear SVM)

### Text Vectorization

**TF-IDF (Term Frequency-Inverse Document Frequency)** was used to convert tweet text into numerical features.

Configuration:

- Maximum Features: 60,000
- N-gram Range: (1, 2)
- Sublinear TF: True

### Hyperparameter Tuning

GridSearchCV was used to optimize model parameters with 5-fold cross-validation.

Best parameters obtained:

| Model | Best Parameters |
|---|---|
| Naive Bayes | alpha = 0.1 |
| Logistic Regression | C = 5 |
| Linear SVM | C = 0.5 |

The best TF-IDF configuration for all three models was 60,000 features with an n-gram range of (1, 2).

### Model Comparison

After hyperparameter tuning, all three models were evaluated on the test dataset.

| Model | Test Accuracy |
|---|---:|
| Multinomial Naive Bayes | 77.30% |
| Logistic Regression | **80.84%** |
| Linear SVM | 80.80% |

**Best Model: Logistic Regression**

Logistic Regression achieved the highest test accuracy and was selected as the final model.

## 📈 Model Evaluation

The final Logistic Regression model was evaluated using a classification report and confusion matrix.

### Classification Report

| Sentiment | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.87 | 0.89 | 0.88 | 1816 |
| Neutral | 0.66 | 0.61 | 0.63 | 612 |
| Positive | 0.75 | 0.75 | 0.75 | 458 |

### Overall Performance

| Metric | Score |
|---|---:|
| Accuracy | **80.84%** |
| Macro Precision | 0.76 |
| Macro Recall | 0.75 |
| Macro F1-Score | 0.75 |
| Weighted Precision | 0.81 |
| Weighted Recall | 0.81 |
| Weighted F1-Score | 0.81 |

### Confusion Matrix

The confusion matrix shows the actual and predicted sentiment classifications.

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 1615 | 148 | 53 |
| Neutral | 177 | 374 | 61 |
| Positive | 69 | 45 | 344 |

### Key Findings

- Achieved 80.84% test accuracy.
- Correctly identified 89% of actual negative tweets.
- Achieved an F1-score of 0.88 for negative sentiment.
- Logistic Regression performed slightly better than Linear SVM.
- GridSearchCV helped optimize model hyperparameters.

## 🖥️ Streamlit Application

The Streamlit application provides an interactive interface for analyzing airline tweet sentiments.

### ✈️ Airline Sentiment Analysis Dashboard

<p align="center">
  <img src="images/dashboard.png" width="100%" alt="Airline Tweet Sentiment Dashboard"/>
</p>

### 🔮 Tweet Sentiment Prediction

<p align="center">
  <img src="images/sentiment prediction.png" width="100%" alt="Sentiment Prediction"/>
</p>

### 📊 Model Information

<p align="center">
  <img src="images/model_info.png" width="100%" alt="Model Information"/>
</p>

## 🚀 Model Deployment

The trained NLP model is integrated into two applications.

### 1. Streamlit Application

- Interactive user interface.
- Accepts custom tweet input.
- Displays predicted sentiment.
- Provides model information and visualizations.

### 2. FastAPI Application

- Provides a REST API for sentiment prediction.
- Accepts tweet text as input.
- Returns the predicted sentiment.
- Provides interactive API documentation through Swagger UI.

## 🐳 Docker Deployment

The FastAPI application is containerized using Docker to make deployment and execution easier across different environments.

**Docker Hub Repository:**

[Airline Tweet Sentiment API - Docker Hub](https://hub.docker.com/repository/docker/tirthdabhi/airline-tweet-sentiment-api/general)

### Pull the Docker Image

```bash
docker pull tirthdabhi/airline-tweet-sentiment-api:latest
```

### Run the Docker Container

```bash
docker run -d -p 8000:8000 --name airline-sentiment-api tirthdabhi/airline-tweet-sentiment-api:latest
```

### Access API Documentation

Open your browser:

```text
http://localhost:8000/docs
```

You can use Swagger UI to test the sentiment prediction endpoint.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Natural Language Processing | NLTK, Text Preprocessing, TF-IDF |
| Machine Learning | Scikit-learn |
| Model Optimization | GridSearchCV |
| Dashboard | Streamlit |
| API Development | FastAPI |
| Model Serialization | Joblib |
| Containerization | Docker |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Image Repository | Docker Hub |

## 📁 Project Structure

```text
Airline-Tweet-Sentiment-NLP/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── notebooks/
│
├── images/
│   ├── dashboard.png
│   ├── model_info.png
│   └── sentiment prediction.png
│
├── tweet_sentiment_model.pkl
│
├── requirements.txt
├── Dockerfile
└── README.md
```

## 💻 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/tirth-dabhi16/Airline-Tweet-Sentiment-NLP.git
```

### 2. Navigate to the Project

```bash
cd Airline-Tweet-Sentiment-NLP
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run frontend/app.py
```

### 6. Run the FastAPI Application

```bash
uvicorn backend.main:app --reload
```

### 7. Access API Documentation

```text
http://127.0.0.1:8000/docs
```

## 📚 What I Learned

- Understanding the complete NLP workflow.
- Performing text cleaning and preprocessing.
- Applying tokenization, stemming and lemmatization.
- Using TF-IDF for text feature extraction.
- Training and comparing Machine Learning classification models.
- Applying GridSearchCV with 5-fold cross-validation.
- Evaluating multiclass classification performance.
- Visualizing model results using confusion matrices.
- Building interactive applications using Streamlit.
- Developing REST APIs using FastAPI.
- Deploying Machine Learning models using Docker.
- Publishing Docker images on Docker Hub.

## 🙏 Acknowledgement

This project helped me gain practical experience in Natural Language Processing and Machine Learning by developing an end-to-end airline tweet sentiment classification system.

From text preprocessing and model development to application building and API deployment, this project strengthened my understanding of building and deploying Machine Learning solutions.

Thank you for visiting this repository! ⭐

## 👨‍💻 Author

**Tirth Dabhi**

Computer Engineering Student | Data Science & AI Enthusiast
