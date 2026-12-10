from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / 'diabetes.csv')
X = data.drop(columns='Outcome')
y = data['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def metrics(model):
    pred = model.predict(X_test)
    return [accuracy_score(y_test, pred), precision_score(y_test, pred, zero_division=0),
            recall_score(y_test, pred, zero_division=0), f1_score(y_test, pred, zero_division=0),
            roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])]

def save(name):
    plt.tight_layout()
    plt.savefig(folder / (name + '.png'), dpi=150)
    plt.close()
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

models = {'Logistic Regression': LogisticRegression(), 'Decision Tree': DecisionTreeClassifier(random_state=42)}
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    results.append([name, *metrics(model)])
results = pd.DataFrame(results, columns=['Модель', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC AUC'])
print(results.round(4).to_string(index=False))
print('По F1 предпочтительнее:', results.loc[results.F1.idxmax(), 'Модель'])
print('F1 учитывает precision и recall положительного класса, что важно при дисбалансе классов.')
depths = list(range(1, 16))
scores = [cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=42), X_train, y_train, cv=cv, scoring='f1').mean() for d in depths]
best = depths[np.argmax(scores)]
print('Оптимальная глубина:', best, 'F1 CV:', max(scores))
plt.figure(figsize=(8,5)); plt.plot(depths, scores, 'o-'); plt.xlabel('Глубина'); plt.ylabel('F1 CV'); plt.grid(); save('depth')
model = DecisionTreeClassifier(max_depth=best, random_state=42).fit(X_train, y_train)
print('Метрики оптимального дерева:', dict(zip(results.columns[1:], metrics(model))))
plt.figure(figsize=(max(14, 2**best * 1.5), 7)); plot_tree(model, feature_names=list(X.columns), class_names=['0','1'], filled=True, fontsize=8); save('tree')
plt.figure(figsize=(9,5)); plt.bar(X.columns, model.feature_importances_); plt.xticks(rotation=35, ha='right'); plt.ylabel('Важность'); save('importance')
RocCurveDisplay.from_estimator(model, X_test, y_test); plt.plot([0,1],[0,1],'--'); save('roc')
PrecisionRecallDisplay.from_estimator(model, X_test, y_test); save('pr')
