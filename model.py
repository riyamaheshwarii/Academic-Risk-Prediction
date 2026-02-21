import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#loading csv dataset
df = pd.read_csv("data/student_dropout.csv")

df = df.drop(["Grade_1", "Grade_2", "Final_Grade"], axis=1)

#separating features and target variable
X=df.drop("Dropped_Out",axis=1)
y= df["Dropped_Out"]

#encoding categorical variables
X= pd.get_dummies(X, drop_first=True)

#convert target values to integer
y = y.astype(int)

#train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#to train normal logistic regression
model = LogisticRegression(class_weight="balanced",max_iter=10000)        #class balancing because initially the model was giving high accuracy but low recall for '1' which meant that it was favoring the majority class
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("Accuracy Score: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix :\n",confusion_matrix(y_test,y_pred))
print("Classification Report: \n",classification_report(y_test,y_pred))

