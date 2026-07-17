import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create static folder
os.makedirs("static", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

# Missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop("Cabin", axis=1, inplace=True)

print(df.info())
print(df.describe())

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("static/survival_count.png")
plt.close()

# Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.savefig("static/gender.png")
plt.close()

# Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("static/age.png")
plt.close()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True,
            cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("static/heatmap.png")
plt.close()

print("Analysis Completed Successfully!")