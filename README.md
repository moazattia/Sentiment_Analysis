# Sentiment Analysis on Twitter Data

## 📌 Project Overview

This project focuses on performing Sentiment Analysis on Twitter data to classify tweets into positive or negative sentiments. The workflow includes extensive data preprocessing, Exploratory Data Analysis (EDA), and the implementation of multiple feature extraction techniques (BOW, TF-IDF, Word2Vec, GloVe) to train a Support Vector Machine (SVM) classifier.

## 📂 Dataset

The project uses the Sentiment140 dataset (testdata.manual.2009.06.14.csv), which contains 1.6 million tweets extracted using the Twitter API.

Target: Polarity of the tweet (0 = negative, 2 = neutral, 4 = positive).

Text: The content of the tweet.

## 🛠️ Technologies & Libraries Used

Python 3.x

Data Manipulation: pandas, numpy

Visualization: matplotlib, seaborn, wordcloud

Natural Language Processing: nltk, spacy, gensim

Machine Learning: scikit-learn (SVM, Vectorizers), imblearn (SMOTE for class imbalance)

Model Persistence: joblib

## ⚙️ Key Features & Workflow

1. Data Cleaning & Preprocessing
   Raw tweets are cleaned to improve model performance:

Lowercasing text.

Removing URLs, HTML tags, and user mentions (@username).

Removing special characters, numbers, and punctuations.

Tokenization & Lemmatization using NLTK.

Removing Stopwords.

2. Exploratory Data Analysis (EDA)
   Visualized the distribution of sentiment classes (Negative vs. Positive).

Analyzed the length of tweets.

Generated WordClouds to visualize common words in positive and negative tweets.

Extracted and analyzed hashtags.

3. Feature Extraction (Vectorization)
   The project experiments with multiple techniques to convert text into numerical vectors:

Bag of Words (BoW): Using CountVectorizer.

TF-IDF: Using TfidfVectorizer.

Word2Vec: Training custom embeddings using gensim.

GloVe: Utilizing pre-trained vectors via spacy (en_core_web_md).

4. Model Training
   Algorithm: Support Vector Machine (SVM).

Handling Imbalance: Applied SMOTE (Synthetic Minority Over-sampling Technique) to balance the dataset before training.

Evaluation: The models are evaluated based on Accuracy.

5. Model Saving
   The best-performing model (SVM with TF-IDF) is serialized and saved as svc_tfidf.pkl for future inference.

## 🚀 How to Run

Clone the repository:

Bash
git clone https://github.com/moazattia/Sentiment_Analysis.git
Install dependencies:

Bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk spacy gensim imbalanced-learn wordcloud
python -m spacy download en_core_web_md
Run the Notebook: Open notebook.ipynb in Jupyter Notebook or JupyterLab and execute the cells sequentially.

## 📊 Results

The project compares the accuracy of SVM across different vectorization strategies:

SVM + Bag of Words

SVM + TF-IDF

SVM + Word2Vec

SVM + GloVe

## 📝 License

This project is open-source and available under the MIT License.
