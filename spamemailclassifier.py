# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'message': [
        "Congratulations! You won a free mobile",
        "Meeting at 10 AM tomorrow",
        "Claim your cash reward now",
        "Please complete your assignment",
        "You won a lottery prize",
        "Let's go for lunch",
        "Get free coupons now",
        "Project submission deadline is today"
    ],
    'label': [
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham",
        "spam",
        "ham"
    ]
}

# Create dataframe
df = pd.DataFrame(data)

# Features and target
X = df['message']
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Convert text into numerical form
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict a new message
new_message = ["Congratulations! You won ₹50,000"]

new_message_vector = vectorizer.transform(new_message)

prediction = model.predict(new_message_vector)

print("Message:", new_message[0])
print("Prediction:", prediction[0])