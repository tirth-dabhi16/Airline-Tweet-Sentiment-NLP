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

Airline Tweet Sentiment Analysis is an end-to-end Natural Language Processing (NLP) project that analyzes customer opinions about different airlines through tweets.

The project classifies tweets into three sentiment categories:

- **Negative** 😠
- **Neutral** 😐
- **Positive** 😊

The main objective is to understand customer satisfaction and identify negative feedback using Natural Language Processing and Machine Learning techniques.

The project covers the complete NLP workflow, including data cleaning, Exploratory Data Analysis (EDA), text preprocessing, TF-IDF vectorization, model training, comparison, and evaluation.

Additionally, the trained model is deployed through an interactive Streamlit application and a FastAPI REST API. The API is containerized using Docker and published on Docker Hub.

## 🎯 Key Features

- Exploratory Data Analysis of airline tweets.
- Text cleaning and preprocessing.
- Text feature extraction using TF-IDF.
- Multiclass sentiment classification.
- Training and comparison of Machine Learning models.
- Model evaluation using classification metrics.
- Interactive sentiment prediction using Streamlit.
- REST API development using FastAPI.
- Docker-based API deployment.
- Docker image published on Docker Hub.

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

### Sentiment Distribution

| Sentiment | Records | Percentage |
|---|---:|---:|
| Negative | 9,080 | 62.94% |
| Neutral | 3,057 | 21.19% |
| Positive | 2,290 | 15.87% |
| **Total** | **14,427** | **100%** |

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
Text Vectorization (TF-IDF)
       |
Train-Test Split
       |
Model Training
       |
Model Comparison
       |
Model Evaluation
       |
Model Serialization (Joblib)
       |
       +------------------------+
       |                        |
  Streamlit App             FastAPI App
  Interactive UI              REST API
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
- Customer feedback patterns.
- Visualization of tweet characteristics.

## 🧹 Text Preprocessing

Text preprocessing helps convert raw tweets into a clean format suitable for Machine Learning algorithms.

The preprocessing workflow includes:

- Converting text into lowercase.
- Removing URLs.
- Removing unnecessary characters.
- Removing punctuation and special characters.
- Removing stopwords.
- Cleaning unnecessary spaces.
- Preparing text for feature extraction.

## 🤖 Model Development

Multiple Machine Learning classification algorithms were trained and compared to identify a suitable model for sentiment classification.

Models evaluated include:

- Multinomial Naive Bayes.
- Logistic Regression.
- Other classification models evaluated in the notebook.

### Text Vectorization – TF-IDF

**TF-IDF (Term Frequency-Inverse Document Frequency)** is used to convert textual data into numerical features that Machine Learning algorithms can understand.

It assigns importance to words based on their frequency in a document and across the document collection.

## 📈 Model Evaluation

The models were evaluated using standard classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness |
| Precision | Measures the correctness of positive predictions for each class |
| Recall | Measures how many actual samples are correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Visualizes correct and incorrect predictions |

### Sentiment Classification

The model predicts three sentiment categories:

| Class | Description |
|---|---|
| Negative | Negative customer feedback |
| Neutral | Neutral customer feedback |
| Positive | Positive customer feedback |

The confusion matrix helps analyze classification errors and understand how effectively the model distinguishes between different sentiment categories.

## 🖥️ Streamlit Application Screenshot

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

**Live Application:** [Open Streamlit App](https://airline-tweet-sentiment-nlp-izqczwhmlozd6nohge3vcl.streamlit.app/)

**Deployment Platform:** Streamlit Community Cloud

## 🚀 FastAPI REST API

The trained NLP model is integrated with FastAPI to provide sentiment prediction through a REST API.

Key features:

- Accepts tweet text as input.
- Returns the predicted sentiment.
- Provides REST API endpoints.
- Interactive API documentation through Swagger UI.

### Access API Documentation

After running the API locally, open:

```text
http://localhost:8000/docs
```

## 🐳 Docker Deployment

The FastAPI application is containerized using Docker to simplify deployment and execution across different environments.

**Docker Hub Repository:**

[Airline Tweet Sentiment API – Docker Hub](https://hub.docker.com/repository/docker/tirthdabhi/airline-tweet-sentiment-api/general)

### Pull Docker Image

```bash
docker pull tirthdabhi/airline-tweet-sentiment-api:latest
```

### Run Docker Container

```bash
docker run -d -p 8000:8000 --name airline-sentiment-api tirthdabhi/airline-tweet-sentiment-api:latest
```

### Access Swagger UI

```text
http://localhost:8000/docs
```

You can use Swagger UI to test the sentiment prediction endpoint.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Natural Language Processing | Text Preprocessing, TF-IDF |
| Machine Learning | Scikit-learn |
| Dashboard Development | Streamlit |
| API Development | FastAPI |
| Model Serialization | Joblib |
| Containerization | Docker |
| Image Repository | Docker Hub |
| Development Tools | Jupyter Notebook, VS Code, Git, GitHub |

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

### 2. Navigate to the Project Directory

```bash
cd Airline-Tweet-Sentiment-NLP
```

### 3. Create a Virtual Environment (Optional)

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

### 7. Access the API Documentation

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
