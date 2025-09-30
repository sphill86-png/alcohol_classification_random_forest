import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
student_df = pd.read_csv("data//student-mat.csv")
binary_cols = [
    'schoolsup','famsup','paid','activities',
    'nursery','higher','internet','romantic'
]
# Preprocess
student_df['Pass'] = (student_df['G3'] >= 10).astype(int)
student_df[binary_cols] = student_df[binary_cols].apply(lambda col: col.map({'yes':1, 'no':0}))
student_df['isRural'] = student_df['address'].map({'R':1, 'U':0})
student_df['isMale'] = student_df['sex'].map({'M':1, 'F':0})
student_df['parentsApart'] = student_df['Pstatus'].map({'A':1, 'T':0})
student_df['smallFamily'] = student_df['famsize'].map({'LE3':1, 'GT3':0})

student_df = pd.get_dummies(
    student_df,
    columns=['guardian','reason','Mjob','Fjob'],
    drop_first=True
)
# drop the redundant columns
student_df = student_df.drop(columns=['Pstatus','sex','address','famsize'])
# Seperate data into X and y
dt_features = [
    'age','Medu','Fedu',
    'isMale','isRural','parentsApart','smallFamily',
    'schoolsup','famsup','paid','activities',
    'nursery','higher','internet','romantic',
    'traveltime','studytime','failures',
    'famrel','freetime','goout','health','absences',
    'Dalc','Walc'
]
X_dt = student_df[dt_features]
X_rf = student_df.drop(columns=['Pass','school','G1','G2','G3'])
y = student_df['Pass']
print(X_rf.dtypes[X_rf.dtypes == 'object'])
# Split!
skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=68)
dt = DecisionTreeClassifier(max_depth=None, random_state=42)
dt_scores = cross_val_score(dt, X_dt, y, cv=skf, scoring='accuracy')
print("Decision Tree fold accuracies:", dt_scores)
print("Decision Tree mean accuracy:", np.mean(dt_scores))
print("Decision Tree std dev:", np.std(dt_scores))

rf = RandomForestClassifier(n_estimators=100,random_state=42)
rf_scores = cross_val_score(rf, X_rf,y, cv = skf, scoring='accuracy')
print("Random Forest fold accuracies:", rf_scores)
print("Random Forest mean accuracy:", np.mean(rf_scores))
print("Random Forest std dev:", np.std(rf_scores))

# Train random forest on the full dataset
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_rf, y)

importances = rf.feature_importances_
features = X_rf.columns

feat_importances = pd.DataFrame({'Feature': features, 'Importance': importances})
feat_importances = feat_importances.sort_values(by='Importance', ascending=False)

print(feat_importances.head(10)) 

# visualize!
plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=feat_importances.head(15), palette="viridis")
plt.title("Top 15 Feature Importances in Random Forest")
plt.show()


