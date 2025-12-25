import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# TRAINING

# Load training dataset (rename train.csv -> titanic.csv if you want)
df = pd.read_csv("titanic.csv")

#Age and Fare are numeric data types, hence we use median for filling in the missing values
#Embarked is a categorical data types, hence we use mode for filling in the missing values
age_median = df["Age"].median()
fare_median = df["Fare"].median()
embarked_mode = df["Embarked"].mode()[0]

# Feature engineering: HasCabin
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df.drop("Cabin", axis=1, inplace=True)

# Handle missing values
df["Age"] = df["Age"].fillna(age_median)
df["Fare"] = df["Fare"].fillna(fare_median)
df["Embarked"] = df["Embarked"].fillna(embarked_mode)

# Encoding the Sex Attribute
df["Sex"] = df["Sex"].map({"male": 1, "female": 0})

# One-hot encoding Embarked Attribute
df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", drop_first=True)

# Drop useless columns
df.drop(["Name", "Ticket", "PassengerId"], axis=1, inplace=True)

# Define features and target
y = df["Survived"]
X = df.drop("Survived", axis=1)

df.to_csv("train_preprocessed.csv", index=False)

# Train-validation split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=21
)

# Train Logistic Regression model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# PHASE 2: TEST DATA

test_df = pd.read_csv("test.csv")

# Fill missing values using TRAIN statistics
test_df["Age"] = test_df["Age"].fillna(age_median)
test_df["Fare"] = test_df["Fare"].fillna(fare_median)
test_df["Embarked"] = test_df["Embarked"].fillna(embarked_mode)

# Feature engineering: HasCabin
test_df["HasCabin"] = test_df["Cabin"].notnull().astype(int)
test_df.drop("Cabin", axis=1, inplace=True)

test_df["Sex"] = test_df["Sex"].map({"male": 1, "female": 0})

test_df = pd.get_dummies(test_df, columns=["Embarked"], prefix="Embarked", drop_first=True)

# Ensure test columns match training columns
for col in X.columns:
    if col not in test_df.columns:
        test_df[col] = 0

# Align column order
test_features = test_df[X.columns]

test_df.to_csv("test_preprocessed.csv", index=False)

# Predict on test data
test_preds = model.predict(test_features)

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": test_preds
})

submission.to_csv("submission.csv", index=False)
print("Saved submission.csv with", len(submission), "rows")
