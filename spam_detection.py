# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# Sample Dataset
# -----------------------------
# 1 = spam, 0 = ham
data = pd.DataFrame({
    "message": [
        "Congratulations! You won a free lottery",
        "Call me when you are free",
        "Win cash prizes now",
        "Let's meet tomorrow",
        "Free offer just for you",
        "Are you coming to class today?",
        "Claim your reward now",
        "See you at the office",
        "You have won a free iPhone",
        "Reminder: Your appointment is tomorrow",
        "Free entry to contest, click now",
        "Can you pick me up later?",
        "Congratulations! Claim your reward",
        "Don't forget the meeting at 5PM"
    ],
    "label": [1,0,1,0,1,0,1,0,1,0,1,0,1,0]
})

# -----------------------------
# Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.2, random_state=42
)

# -----------------------------
# Text feature extraction
# -----------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# Train Naive Bayes model
# -----------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -----------------------------
# Evaluate model
# -----------------------------
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# -----------------------------
# User input for testing
# -----------------------------
while True:
    user_msg = input("Enter message to classify (or 'exit' to quit): ")
    if user_msg.lower() == "exit":
        break
    user_vec = vectorizer.transform([user_msg])
    prediction = model.predict(user_vec)
    print("Prediction:", "Spam" if prediction[0] == 1 else "Ham")