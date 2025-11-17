import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score



X_train=pd.read_csv("X_train.csv")
y_train=pd.read_csv("y_train.csv")
X_test=pd.read_csv("X_test.csv")
y_test=pd.read_csv("y_test.csv")

print(f"Dimensiunea setului de antrenament: {X_train.shape}")
print(f"Dimensiunea setului de test: {X_test.shape}")
# Verifică dimensiunile seturilor
print("Setul de antrenament X:", X_train.shape)
print("Setul de test X:", X_test.shape)
print("Setul de antrenament y:", y_train.shape)
print("Setul de test y:", y_test.shape)

X_test.loc[X_test['Sex'] == 'Male', 'Previous_Gestational_Diabetes'] = 0
X_train.loc[X_train['Sex'] == 'Male', 'Previous_Gestational_Diabetes'] = 0
#print(X_test[['Sex', 'Previous_Gestational_Diabetes']].head(10))

#gasim coloanele cu valori lipsa
missing_columns = []
for column in X_train.select_dtypes(include=['number']).columns:
    zero_count = (X_train[column] == 0).sum()
    if zero_count > 0:
        missing_columns.append(column)
#print(missing_columns)

#valorile de 0 din urea si chol devin media valorilor nenule
train_mean = X_train[X_train['Serum_Urate'] != 0]['Serum_Urate'].mean()
X_train['Serum_Urate'] = X_train['Serum_Urate'].replace(0, train_mean)
train_mean = X_train[X_train['Cholesterol_Total'] != 0]['Cholesterol_Total'].mean()
X_train['Cholesterol_Total'] = X_train['Cholesterol_Total'].replace(0, train_mean)
#variabilele nule din HbA1c devin valoarea cea mai frecventa
train_mode = X_train[X_train['HbA1c'] != 0]['HbA1c'].mode()[0]
X_train['HbA1c'] = X_train['HbA1c'].replace(0, train_mode)

#print(X_train[['Serum_Urate', 'Cholesterol_Total']].head(10))

missing_columns = []
for column in X_test.select_dtypes(include=['number']).columns:
    zero_count = (X_test[column] == 0).sum()
    if zero_count > 0:
        missing_columns.append(column)
#print(missing_columns)

#valorile de 0 din urea si chol devin media valorilor nenule
test_mean = X_test[X_test['Serum_Urate'] != 0]['Serum_Urate'].mean()
X_test['Serum_Urate'] = X_test['Serum_Urate'].replace(0, test_mean)
test_mean = X_test[X_test['Cholesterol_Total'] != 0]['Cholesterol_Total'].mean()
X_test['Cholesterol_Total'] = X_test['Cholesterol_Total'].replace(0, test_mean)
#variabilele nule din HbA1c devin valoarea cea mai frecventa
test_mode = X_test[X_test['HbA1c'] != 0]['HbA1c'].mode()[0]
X_test['HbA1c'] = X_test['HbA1c'].replace(0, test_mode)

scaler = StandardScaler()
num_cols = X_train.select_dtypes(include=['number']).columns
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

for col in X_train.select_dtypes(include=['object']).columns:
    #transformam datele tip categorie in date numerice
    X_train[col] = pd.factorize(X_train[col])[0]
    X_test[col] = pd.factorize(X_test[col])[0]

y_train = y_train.values.ravel()
y_test = y_test.values.ravel()
# folosim randomForescClassifier pentru a antrena modelul
model=RandomForestClassifier()
model.fit(X_train,y_train)


# acuratete
accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

#date legate de model
y_pred=model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
print(f"Acuratețe (Accuracy): {accuracy:.2f}")
print(f"Precizie (Precision): {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-score: {f1:.2f}")

#matricea de confuzie
cm = confusion_matrix(y_test, y_pred)
# label pt matricea de confuzie
labels = sorted(set(y_test) | set(y_pred))

# Plot the confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.title("Matricea de Confuzie")
plt.xlabel('Predicții')
plt.ylabel('Realitate')
plt.savefig('confusion_matrix.png', bbox_inches='tight')
plt.close()

#pairplot
plot_data = X_train[['HbA1c', 'BMI', 'Cholesterol_Total']].copy()
plot_data['Diabet'] = y_train
sns.pairplot(plot_data, 
             hue='Diabet', 
             palette='coolwarm',
             plot_kws={'alpha': 0.7})
plt.suptitle("Pair Plot of Training Data", y=1.02)
plt.savefig('pairplot_coolwarm.png', bbox_inches='tight', dpi=300)
plt.close()
plt.close('all')
