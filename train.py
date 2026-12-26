import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv("dataset/phishing_email.csv")

# Features and labels
X = df["text_combined"]
y = df["label"]

# Convert text to numbers
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

# Calculate Correct and Incorrect Predictions
correct = cm[0][0] + cm[1][1]
incorrect = cm[0][1] + cm[1][0]

print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

# Simple Bar Graph
labels = ["Correct", "Incorrect"]
values = [correct, incorrect]

plt.figure(figsize=(6,4))
plt.bar(labels, values)
plt.title("Phishing Email Detection Results")
plt.ylabel("Number of Emails")

# Show values on top of bars
for i, v in enumerate(values):
    plt.text(i, v + 50, str(v), ha='center')

plt.show()
while True:
    email = input("\nEnter Email Text: ")

    email_vector = vectorizer.transform([email])

    prediction = model.predict(email_vector)

    if prediction[0] == 1:
        print("⚠️ PHISHING EMAIL")
    else:
        print("✅ SAFE EMAIL")