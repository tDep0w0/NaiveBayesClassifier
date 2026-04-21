# Naive Bayes Sentiment Classifier

This repository contains a custom implementation of a **Naive Bayes Classifier** in Python, designed specifically for sentiment analysis (classifying text into "positive" or "negative" categories).

## Project Overview

- `main.py`: The entry point of the application. It loads the dataset, trains the Naive Bayes model, runs predictions on the testing data, and prints out performance metrics (Accuracy, Precision, Recall, and Confusion Matrix values).
- `naive_bayes.py`: Contains the `NaiveBayes` class, implementing the math behind the probabilistic classifier, including document/label fitting and Laplace smoothing.
- `utils.py`: Handles data ingestion from CSV files and performs text preprocessing. It utilizes `nltk` and regex to clean the text, remove stop words, spaces, inline HTML break tags, and punctuation before building the feature vocabulary.

## Setup Instructions

### 1. Set Up Virtual Environment

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python3 -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies
Run the following command to download the required Python libraries:
```bash
pip install pandas nltk
```

### 3. Run the Classifier
To calculate the model's metrics on the test data, run:
```bash
python main.py
```

## Output
When executed, `main.py` will print the evaluation metrics to the standard output:
- True Positives / True Negatives
- False Positives / False Negatives
- Accuracy
- Precision
- Recall
