import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

student_df = pd.read_csv("data//student-mat.csv")
'''
# check for nulls
null_counts = student_df.isnull().sum()
print("Missing values per column:\n", null_counts)
# handle nulls
if null_counts.sum() > 0:
    student_df = student_df.dropna()  
    print("Nulls found and handled.")
else:
    print("No missing values found.")
'''
categorical_cols = student_df.select_dtypes(include=['object']).columns
print("Categorical:", list(categorical_cols))
'''
# exploration of specfic features
print(student_df['Fjob'].value_counts() )
print( student_df['Mjob'].value_counts())
print( student_df['reason'].value_counts())
'''
# Create Pass/Fail column based on G3
student_df['Pass'] = (student_df['G3'] >= 10).astype(int)
''' Commenting out exploration code, but keeping it here for record purposes
# Check class balance
print(student_df['Pass'].value_counts())

sns.countplot(x='Pass', data=student_df)
plt.title("Class Distribution: Pass vs Fail")
plt.xlabel("Class (0 = Fail, 1 = Pass)")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(student_df['G3'], bins=20, kde=True, color="skyblue")  # kde=True adds curve
plt.axvline(10, color='red', linestyle='--', label="Passing Threshold (10)")
plt.title("Distribution of Final Grades (G3)")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Count")
plt.legend()
plt.show()
'''

# full hot encoding cateogorical string values

# binary values
binary_cols = [
    'schoolsup','famsup','paid','activities',
    'nursery','higher','internet','romantic'
]
student_df[binary_cols] = student_df[binary_cols].apply(lambda col: col.map({'yes':1, 'no':0}))

# string values
student_df['isRural'] = student_df['address'].map({'R':1, 'U':0})
student_df['isMale'] = student_df['sex'].map({'M':1, 'F':0})
student_df['parentsApart'] = student_df['Pstatus'].map({'A':1, 'T':0})
student_df['smallFamily'] = student_df['famsize'].map({'LE3':1, 'GT3':0})
# custom encoding for guardian EXPLORATION ONLY
student_df = pd.get_dummies(student_df, columns=['guardian']) # I don't use drop_first=True in EDA because I want to plot all of these
#print(student_df.filter(like='guardian').head())

# --- Feature Groups ---
# 1. Context & Demographics
context_vars = [
    'isMale','age','isRural','smallFamily','parentsApart',
    'guardian_mother','guardian_other','Medu','Fedu'
]

# 2. Study Access & Support
support_vars = [
    'traveltime','studytime','schoolsup','famsup','paid',
    'activities','nursery','higher','internet'
]

# 3. Social & Well-Being
social_vars = [
    'famrel','freetime','goout','romantic','health','absences'
]

# 4. Alcohol Use
alcohol_vars = ['Dalc','Walc']

# 5. Performance (for exploration only — exclude G1/G2 in modeling)
performance_vars = ['G1','G2','G3']

# 6. Alcohol with other factors
alcohol_vars_O = ['Dalc','Walc','traveltime','studytime','schoolsup','famsup']

# --- Pairplots ---
# Context & Demographics
sns.pairplot(student_df, vars=context_vars, hue='Pass')
plt.suptitle("Context & Demographics vs Pass/Fail", y=1.02)
plt.show()

# Study Access & Support
sns.pairplot(student_df, vars=support_vars, hue='Pass')
plt.suptitle("Study Access & Support vs Pass/Fail", y=1.02)
plt.show()

# Social & Well-Being
sns.pairplot(student_df, vars=social_vars, hue='Pass')
plt.suptitle("Social & Well-Being vs Pass/Fail", y=1.02)
plt.show()

# Alcohol Use
sns.pairplot(student_df, vars=alcohol_vars, hue='Pass')
plt.suptitle("Alcohol Use vs Pass/Fail", y=1.02)
plt.show()

# Performance (exploratory only)
sns.pairplot(student_df, vars=performance_vars, hue='Pass')
plt.suptitle("Performance Variables vs Pass/Fail", y=1.02)
plt.show()
'''
'''
# explore our cateogorical values with countplots
new_binary_cols = [
    'isMale','isRural','smallFamily','parentsApart',
    'schoolsup','famsup','paid','activities',
    'nursery','higher','internet','romantic'
]
for col in new_binary_cols:
    plt.figure(figsize=(5,3))
    sns.countplot(x=col, hue='Pass', data=student_df)
    plt.title(f"Pass/Fail Distribution by {col}")
    plt.show()
'''
sns.countplot(x='guardian', hue='Pass', data=student_df)
plt.title("Pass/Fail Distribution by Guardian")
plt.show()
'''