# heart-disease-analysisxxxxxxx
# STEP 1: Import Libraries
from mimetypes import init

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# STEP 2: Load Dataset
df = pd.read_csv("heart.csv")

# STEP 3: Basic Info
print("First 50 Rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

print("\nSummary Statistics:\n", df.describe())

# STEP 4: Check Missing Values
print("\nMissing Values:\n", df.isnull().sum())

# STEP 5: Target Distribution
print("\nTarget Count:\n", df['target'].value_counts())

# STEP 6: Plot Target Count
sns.countplot(x='target', data=df)
plt.title("Heart Disease Distribution")
plt.show()

# STEP 7: Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# STEP 8: Prepare Data
X = df.drop("target", axis=1)
y = df["target"]

# STEP 9: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# STEP 10: Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# STEP 11: Predictions
y_pred = model.predict(X_test)

# STEP 12: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
