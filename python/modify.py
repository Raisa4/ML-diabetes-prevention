import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split

np.random.seed(42)
data=pd.read_csv("diabetes_dataset.csv")
data=data.drop(columns=['id','Waist_Circumference','GGT','Alcohol_Consumption','Smoking_Status','Family_History_of_Diabetes',
                        'Blood_Pressure_Systolic','Blood_Pressure_Diastolic','Cholesterol_HDL','Cholesterol_LDL'])

data['Diabetes'] =((data['Fasting_Blood_Glucose'] >= 126) | (data['HbA1c'] > 6.5)).astype(int)

noise = np.random.uniform(low=-20, high=30, size=len(data))

# adaugă noise la coloana Fasting_Blood_Glucose
data['Fasting_Blood_Glucose'] = data['Fasting_Blood_Glucose'] + noise
# rotunjire
data['Fasting_Blood_Glucose'] = data['Fasting_Blood_Glucose'].round()

data=data.drop(columns=['Fasting_Blood_Glucose'])

data.loc[data.sample(frac=0.01).index, 'Dietary_Intake_Calories'] += np.random.randint(700, 1001, size=int(len(data)*0.01))
data.loc[data.sample(frac=0.1435).index, 'Serum_Urate'] = 0
data.loc[data.sample(frac=0.2576).index, 'Cholesterol_Total'] = 0
data.loc[data.sample(frac=0.33).index, 'HbA1c'] = 0
data['insulin_resistance'] = (((data['HbA1c'] * data['BMI']) / (data['Cholesterol_Total']+1))/200+1).round().astype(int)
data.to_csv("data.csv",index=False)

X = data.drop('Diabetes', axis=1)  
y = data['Diabetes']  
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train.to_csv("X_train.csv",index=False)
y_train.to_csv("y_train.csv",index=False)
X_test.to_csv("X_test.csv",index=False)
y_test.to_csv("y_test.csv",index=False)