
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

data_path = "/home/sharith/Downloads/cancer_data/TCGA-PANCAN-HiSeq-801x20531"

X_df = pd.read_csv(data_path + "/data.csv")
y_df = pd.read_csv(data_path + "/labels.csv")

X_df = X_df.rename(columns={"Unnamed: 0": "sample"})
y_df = y_df.rename(columns={"Unnamed: 0": "sample"})

df = X_df.merge(y_df, on="sample", how="inner", validate="one_to_one")

X = df.drop(columns=["sample", "Class"])
y = df["Class"]

print("Dataset shape:", X.shape)
print("\nCancer class counts:")
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

with open("results.txt", "w") as f:
    f.write("Cancer Classification using Decision Tree\n")
    f.write(f"Dataset shape: {X.shape}\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    f.write(classification_report(y_test, y_pred, zero_division=0))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    xticks_rotation="vertical"
)
plt.title("Cancer Classification - Decision Tree")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()

plt.figure(figsize=(20, 10))
plot_tree(
    model,
    max_depth=3,
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree for Cancer Classification")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=200)
plt.close()

print("\nSaved results.txt, confusion_matrix.png, and decision_tree.png")

