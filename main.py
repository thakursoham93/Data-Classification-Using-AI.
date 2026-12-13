"""
Project 2: Data Classification Using AI
Beginner-friendly classification using the Iris dataset.
"""
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():
    # Load and explore the dataset
    iris = load_iris(as_frame=True)
    data = iris.frame

    print("=" * 55)
    print("       DATA CLASSIFICATION USING AI")
    print("=" * 55)
    print("\nFirst five rows:")
    print(data.head())
    print("\nDataset shape:", data.shape)
    print("\nClass distribution:")
    print(data["target"].value_counts().sort_index())

    # Separate input features and output labels
    X = data.drop(columns=["target"])
    y = data["target"]

    # Split into 80% training data and 20% testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train a Decision Tree classification model
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate the model
    predictions = model.predict(X_test)
    print("\nModel: Decision Tree Classifier")
    print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, predictions,
                                target_names=iris.target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    # Predict the class of one example flower
    sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
    predicted = model.predict(sample)[0]
    print("\nSample prediction:", iris.target_names[predicted])


if __name__ == "__main__":
    main()
