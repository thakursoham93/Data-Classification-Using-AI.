# Project 2: Data Classification Using AI

A beginner-friendly machine-learning project that builds a classification model using the Iris flower dataset.

## Goal
Load and understand a dataset, split it into training and testing sets, and apply a simple classification algorithm.

## Dataset
The Iris dataset is included with scikit-learn, so no separate download is needed. It contains four flower measurements and three species labels.

## Algorithm
A **Decision Tree Classifier**, a supervised-learning algorithm that learns decision rules from labelled examples.

## Project structure
```text
Data_Classification_AI/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run in VS Code

1. Install Python and the Microsoft Python extension.
2. Open this folder in VS Code.
3. Open **Terminal → New Terminal**.
4. (Optional) Create and activate a virtual environment:

   Windows:
   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

6. Run:
   ```bash
   python main.py
   ```

   If `python` is not recognized on Windows, try `py main.py`.

## What the program does

1. Loads and displays part of the Iris dataset.
2. Shows the dataset dimensions and class distribution.
3. Separates features (inputs) and target labels (outputs).
4. Splits the data into 80% training and 20% testing sets.
5. Trains a Decision Tree classifier.
6. Displays accuracy, a classification report, and a confusion matrix.
7. Predicts the species for an example flower.

## Key skills
Data handling, supervised learning, train/test splitting, model training, classification, and model evaluation.

## Note
The test accuracy is an estimate and may change if the split or model settings are changed. This is a learning project, not a production model.
