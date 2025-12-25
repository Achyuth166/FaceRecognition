import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import getpass

# Load the dataset
data = pd.read_csv("data.csv", on_bad_lines='skip')# Use 'on_bad_lines' instead of 'error_bad_lines'


# Clean the data
data = data.dropna()
data["strength"] = data["strength"].map({0: "Weak", 1: "Medium", 2: "Strong"})

# Function to tokenize passwords
def word(password):
    return [char for char in password]

# Prepare input and output
x = np.array(data["password"])
y = np.array(data["strength"])

# Convert text data into numerical format
tdif = TfidfVectorizer(tokenizer=word)
x = tdif.fit_transform(x)

# Split into training and testing data
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.05, random_state=42)

# Train the model
model = RandomForestClassifier()
model.fit(xtrain, ytrain)

# Check model accuracy
print("Model Accuracy:", model.score(xtest, ytest))

# Get password input from user
user = getpass.getpass("Enter Password: ")
data = tdif.transform([user]).toarray()
output = model.predict(data)
print("Password Strength:", output[0])