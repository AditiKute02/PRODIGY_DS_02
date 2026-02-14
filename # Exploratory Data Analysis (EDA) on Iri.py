# Exploratory Data Analysis (EDA) on Iris Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# 1. Load Dataset
# -----------------------------------

# Load Iris dataset from seaborn
df = sns.load_dataset("iris")

print("First 5 rows of the dataset:")
print(df.head())

# -----------------------------------
# 2. Dataset Overview
# -----------------------------------

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------------
# 3. Data Cleaning
# -----------------------------------

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# No missing values in Iris dataset
# Rename columns for readability (optional)
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species"
]

# -----------------------------------
# 4. Exploratory Data Analysis (EDA)
# -----------------------------------

# Species count
plt.figure(figsize=(6, 4))
sns.countplot(x="species", data=df)
plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

# -----------------------------------
# Sepal Length Distribution
# -----------------------------------

plt.figure(figsize=(6, 4))
plt.hist(df["sepal_length"], bins=20)
plt.title("Sepal Length Distribution")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.show()

# -----------------------------------
# Petal Length vs Species
# -----------------------------------

plt.figure(figsize=(6, 4))
sns.boxplot(x="species", y="petal_length", data=df)
plt.title("Petal Length by Species")
plt.show()

# -----------------------------------
# Sepal Width vs Sepal Length
# -----------------------------------

plt.figure(figsize=(6, 4))
sns.scatterplot(
    x="sepal_length",
    y="sepal_width",
    hue="species",
    data=df
)
plt.title("Sepal Length vs Sepal Width")
plt.show()

# -----------------------------------
# Pairplot (Relationships between variables)
# -----------------------------------

sns.pairplot(df, hue="species")
plt.show()

# -----------------------------------
# Correlation Heatmap
# -----------------------------------

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------------
# 5. Key Insights
# -----------------------------------

print("\nKey Insights:")
print("- Petal length and petal width strongly differentiate species.")
print("- Setosa species is clearly separable from others.")
print("- Sepal features overlap more compared to petal features.")
