import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

X_train=pd.read_csv("X_train.csv")
y_train=pd.read_csv("y_train.csv")
X_test=pd.read_csv("X_test.csv")
y_test=pd.read_csv("y_test.csv")
file = open('analiza.txt', 'w')
#========ANALIZA VALORI LIPSA
def analyze_missing_data(df, dataset_name):
    zero_counts = {}
    csv_nr_cols = len(df)
    #iteram prin coloanele numerice si vedem daca au valori null
    for column in df.select_dtypes(include=['number']).columns:
    #daca gasim valori de 0 atunci punem coloana in dictionar cu tot cu nr de 0-uri
        zero_count = (df[column] == 0).sum()
        if zero_count > 0:
            zero_counts[column] = zero_count
    #afisam doar daca avem 0 pe acea coloana 
    if zero_counts:
        file.write(f"valori 0 in col: {dataset_name}:\n")
        for col, count in zero_counts.items():
            file.write(f"{col}: nr:{count} percent:{round((100*count)/csv_nr_cols,1)}% 0s\n")
    else:
        file.write("nu s-au gasit valori de 0.\n")
# Afisam analiza vlorilor de 0 in train si test
analyze_missing_data(X_train, "X_train")
analyze_missing_data(X_test, "X_test")
analyze_missing_data(y_train, "y_train")
analyze_missing_data(y_test, "y_test")
file.write("\n\n")

#valori numerice
numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

#afisam statisticile cu describe()
num_stats = X_train[numerical_cols].describe().transpose()
file.write(num_stats.to_string(float_format="%.2f"))
file.close()



# creaza directorul daca nu exista
os.makedirs('analysis_plots_Xtrain', exist_ok=True)

# histograma pentru coloanele numerica
numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns

for col in numerical_cols:
    plt.figure(figsize=(12, 9))
    # creaza histograma pt datele din X_train,coloana col,kde=curba de
    # densitate,bins=cat de mare e grupul 30=se grupeaza cate 30 de nr 
    # intr-o categorie
    sns.histplot(data=X_train, x=col, kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.savefig(f'analysis_plots_Xtrain/{col}_histogram.png')
    plt.close()

#  histograma pentru coloanele de categorii
categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

for col in categorical_cols:
    plt.figure(figsize=(12, 9))
    plot = sns.countplot(data=X_train, x=col)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(f'analysis_plots_Xtrain/{col}_countplot.png')
    plt.close()

os.makedirs('analysis_plots_Xtest', exist_ok=True)

# histograma pentru coloanele numerica
numerical_cols = X_test.select_dtypes(include=['int64', 'float64']).columns

for col in numerical_cols:
    plt.figure(figsize=(12, 9))
    # creaza histograma pt datele din X_train,coloana col,kde=curba de
    # densitate,bins=cat de mare e grupul 30=se grupeaza cate 30 de nr 
    # intr-o categorie
    sns.histplot(data=X_train, x=col, kde=True, bins=30)
    plt.title(f'Distribution of {col}')
    plt.savefig(f'analysis_plots_Xtest/{col}_histogram.png')
    plt.close()

#  histograma pentru coloanele de categorii
categorical_cols = X_test.select_dtypes(include=['object', 'category']).columns

for col in categorical_cols:
    plt.figure(figsize=(12, 9))
    plot = sns.countplot(data=X_train, x=col)
    plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(f'analysis_plots_Xtest/{col}_countplot.png')
    plt.close()


#plot calorie by gender in train
pivot = X_train.pivot_table(values='Dietary_Intake_Calories', index='Ethnicity', columns='Sex', aggfunc='mean')
plt.figure(figsize=(12, 9))
plot = pivot.plot(kind='line', stacked=False, figsize=(12, 8), title="Calories Intake by Ethnicity and Gender")
plt.ylabel("Calories")
plt.xticks(rotation=45)
plt.savefig(f'analysis_plots_Xtrain/calories_by_gender.png')
plt.close()

#plot calories by ethnicity in test
pivot = X_test.pivot_table(values='Dietary_Intake_Calories', index='Ethnicity', columns='Sex', aggfunc='mean')
plt.figure(figsize=(12, 9))
plot = pivot.plot(kind='line', stacked=False, figsize=(12, 8), title="Calories Intake by Ethnicity and Gender")
plt.ylabel("Calories")
plt.xticks(rotation=45)
plt.savefig(f'analysis_plots_Xtest/calories_by_gender.png')
plt.close()

#pie ethnicity
plt.figure(figsize=(12, 9))
pivot = X_train.pivot_table(values='BMI', index='Ethnicity', aggfunc='mean')
plot=pivot.plot(kind='pie', y='BMI', autopct='%1.1f%%', figsize=(12, 8), title="BMI Distribution by Ethnicity")
plt.ylabel('')
plt.savefig(f'analysis_plots_Xtrain/Ethnicity_pie.png')
plt.close()


plt.figure(figsize=(12, 9))
pivot = X_test.pivot_table(values='BMI', index='Ethnicity', aggfunc='mean')
plot=pivot.plot(kind='pie', y='BMI', autopct='%1.1f%%', figsize=(12, 8), title="BMI Distribution by Ethnicity")
plt.ylabel('')
plt.savefig(f'analysis_plots_Xtest/Ethnicity_pie.png')
plt.close()

#========ANALIZA CORELATIILOR Xtrain===========

THRESHOLD = 0.4

#matricea corelatiilor
corr_matrix = X_train.select_dtypes(include=['number']).corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f",
            cmap='coolwarm',
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={'label': 'Coeficient de corelație'})

plt.title(f'Corelații', pad=20, fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('analysis_plots_Xtrain/corelatii.png')
plt.close()

#========ANALIZA CORELATIILOR Xtest===========

THRESHOLD = 0.4

#matricea corelatiilor
corr_matrix = X_test.select_dtypes(include=['number']).corr()

#facem histograma
plt.figure(figsize=(12, 9))
sns.heatmap(corr_matrix, 
            annot=True, 
            fmt=".2f",
            cmap='coolwarm',
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            cbar_kws={'label': 'Coeficient de corelație'})

plt.title(f'Corelații', pad=20, fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('analysis_plots_Xtest/corelatii.png')
plt.close()


#========OUTLIERI=========

plt.figure(figsize=(12, 9))
sns.boxplot(data=X_train[numerical_cols], orient='h')
plt.title('Boxplot numerice')
plt.savefig('analysis_plots_Xtrain/trainboxplot_variabile.png')
plt.close()

plt.figure(figsize=(12, 9))
sns.boxplot(data=X_test[numerical_cols], orient='h')
plt.title('Boxplot numerice')
plt.savefig('analysis_plots_Xtest/textboxplot_variabile.png')
plt.close()

#=========ANALIZA RELATIILOR CU VARIABILA TINTA=======
X_train['Diabetes'] = y_train

# 2. Analiza dupa col numerice
for col in X_train.select_dtypes(include=['number']).columns:
    if col != 'Diabetes':
        X_train.boxplot(column=col, by='Diabetes')
        plt.savefig(f'analysis_plots_Xtrain/zboxplot_{col}.png')
        plt.close()

# 3. Analiza dupa colcategorice
for col in X_train.select_dtypes(include=['object']).columns:
    pd.crosstab(X_train[col],X_train['Diabetes']).plot(kind='bar')
    plt.savefig(f'analysis_plots_Xtrain/barchart_{col}.png')
    plt.close()


X_test['Diabetes'] = y_test

# 2. Analiza dupa col numerice
for col in X_test.select_dtypes(include=['number']).columns:
    if col != 'Diabetes':
        X_test.boxplot(column=col, by='Diabetes')
        plt.savefig(f'analysis_plots_Xtest/zboxplot_{col}.png')
        plt.close()

# 3. Analiza dupa col categorice
for col in X_test.select_dtypes(include=['object']).columns:
    pd.crosstab(X_test['Previous_Gestational_Diabetes'],X_test['Sex']).plot(kind='bar')
    plt.savefig(f'analysis_plots_Xtest/GesDiab_byGender.png')
    plt.close()

# analiza Previous_Gestational_Diabetes dupa sex
pd.crosstab(X_test['Previous_Gestational_Diabetes'],X_test['Sex']).plot(kind='bar')
plt.savefig(f'analysis_plots_Xtest/GesDiab_byGender.png')
plt.close()

pd.crosstab(X_train['Previous_Gestational_Diabetes'],X_train['Sex']).plot(kind='bar')
plt.savefig(f'analysis_plots_Xtrain/GesDiab_byGender.png')
plt.close()