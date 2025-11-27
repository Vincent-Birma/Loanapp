import pandas as pd 
import joblib as jb 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

loan = pd.read_csv('loan.csv')

loan['loan_approved'] = loan['loan_approved'].map({True:'Approved',False:'Not Approved'})

X = loan[['income,','credit_score','loan_amount']]
y = loan['loan_approved']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size =0.3,random_state=40)

model = RandomForestClassifier()
model.fit(X_train,y_train)

jb.dump(model, 'credit_score.joblib')
