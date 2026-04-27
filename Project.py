# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────
# LOAD DATA
# ─────────────────────────────
df = pd.read_csv("D:/Research/DDW-0000C-13.csv")
df.columns = df.columns.str.strip()
print(df.info())
print(df.describe())

# ─────────────────────────────
# DATA CLEANING
# ─────────────────────────────
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

# Filter India-level data only (State == 0)
df = df[df['State'] == 0]

# Keep only numeric ages (drop 'All ages', 'Age not stated')
df = df[df['Age'].str.match(r'^\d+$|^100\+$')]
df['Age'] = df['Age'].str.replace('+', '', regex=False).astype(int)
df = df.sort_values('Age').reset_index(drop=True)

print("\nAfter Cleaning:")
print(df[['Age', 'Total Persons', 'Total Males', 'Total Females']].head(10))

# ─────────────────────────────
# SUMMARY STATISTICS
# ─────────────────────────────
cols = ['Total Persons', 'Total Males', 'Total Females', 'Rural Persons', 'Urban Persons']

print("\nDescriptive Statistics:")
print(df[cols].describe())

print("\nSkewness:")
print(df[cols].skew())

print("\nKurtosis:")
print(df[cols].kurt())

# ─────────────────────────────
# CORRELATION
# ─────────────────────────────
print("\nCorrelation Matrix:")
print(df[cols].corr())

# ─────────────────────────────
# OUTLIER DETECTION  (IQR)
# ─────────────────────────────
for col in ['Total Persons', 'Rural Persons', 'Urban Persons']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"Outliers in {col}: {len(outliers)}")


# ─────────────────────────────
# PLOTS
# ─────────────────────────────

# 1. Line Chart - Population by Age
plt.figure()
plt.plot(df['Age'], df['Total Persons'], label='Total')
plt.plot(df['Age'], df['Total Males'],   label='Males')
plt.plot(df['Age'], df['Total Females'], label='Females')
plt.xlabel('Age')
plt.ylabel('Population')
plt.title('Population by Age')
plt.legend()
plt.grid(True)
plt.show()

# 2. Bar Chart - Rural vs Urban (Age Groups)
def age_group(a):
    if a >= 75: return '75+'
    lo = (a // 5) * 5
    return f'{lo}-{lo+4}'

df['Age_Group'] = df['Age'].apply(age_group)
grp = df.groupby('Age_Group')[['Rural Persons', 'Urban Persons']].sum()
grp.plot(kind='bar', figsize=(12, 5))
plt.title('Rural vs Urban by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Population')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Histogram - Total Persons
plt.figure()
sns.histplot(df['Total Persons'], kde=True)
plt.title('Distribution of Total Persons')
plt.xlabel('Population')
plt.show()

# 4. Box Plot - Outlier detection
plt.figure()
df[['Total Persons', 'Rural Persons', 'Urban Persons']].boxplot()
plt.title('Box Plot - Outlier Detection')
plt.ylabel('Population')
plt.show()

# 5. Correlation Heatmap
plt.figure()
sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# 6. Scatter Plot - Rural vs Urban
plt.figure()
plt.scatter(df['Rural Persons'], df['Urban Persons'])
plt.xlabel('Rural Persons')
plt.ylabel('Urban Persons')
plt.title('ScatterPlot: Rural vs Urban Population')
plt.grid(True)
plt.show()

# 7. Line Chart - Gender Gap (Males - Females)
plt.figure()
plt.plot(df['Age'], df['Total Males'] - df['Total Females'], color='red')
plt.xlabel('Age')
plt.ylabel('Population Difference')
plt.title('Gender Gap by Age (Males minus Females)')
plt.grid(True)
plt.show()

# 8. Overlaid Histogram - Rural vs Urban
plt.figure()
sns.histplot(df['Rural Persons'], color='blue', alpha=0.5, label='Rural')
sns.histplot(df['Urban Persons'], color='orange', alpha=0.5, label='Urban')
plt.title('Distribution of Rural vs Urban Population')
plt.xlabel('Population')
plt.legend()
plt.show()

# 9. Pie Chart - Overall Gender Distribution
plt.figure()
total_males = df['Total Males'].sum()
total_females = df['Total Females'].sum()
plt.pie([total_males, total_females], labels=['Males', 'Females'], autopct='%1.1f%%')
plt.title('Overall Gender Distribution')
plt.show()
