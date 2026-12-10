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
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from time import perf_counter

results = []
rf = RandomForestClassifier(random_state=42, n_jobs=1)
t = perf_counter(); rf.fit(X_train, y_train); elapsed = perf_counter()-t
results.append(['Random Forest', elapsed, *metrics(rf)])
for param, values in [('max_depth', range(1,16)), ('max_features', range(1, X.shape[1]+1)), ('n_estimators', [10,25,50,100,150,200])]:
    scores, times = [], []
    for value in values:
        model = RandomForestClassifier(random_state=42, n_jobs=1, **{param:value})
        scores.append(cross_val_score(model, X_train, y_train, cv=cv, scoring='f1').mean())
        t = perf_counter(); model.fit(X_train,y_train); times.append(perf_counter()-t)
    fig, ax = plt.subplots(figsize=(8,5)); ax.plot(values,scores,'o-'); ax.set_xlabel(param); ax.set_ylabel('F1 CV'); ax.grid()
    if param == 'n_estimators':
        ax2 = ax.twinx(); ax2.plot(values,times,'s--',color='orange'); ax2.set_ylabel('Время обучения, с')
    save(param)
    print(param, 'лучшее значение:', list(values)[np.argmax(scores)], 'F1 CV:', max(scores))
configs = [(50,2,0.1),(100,2,0.05),(100,3,0.1),(150,3,0.05),(100,5,0.1),(200,2,0.05)]
scores = []
for n,d,lr in configs:
    model = XGBClassifier(n_estimators=n,max_depth=d,learning_rate=lr,random_state=42,n_jobs=1,eval_metric='logloss')
    score = cross_val_score(model,X_train,y_train,cv=cv,scoring='f1').mean(); scores.append(score)
    print('XGBoost:', n,d,lr,'F1 CV:',round(score,4))
n,d,lr = configs[np.argmax(scores)]
model = XGBClassifier(n_estimators=n,max_depth=d,learning_rate=lr,random_state=42,n_jobs=1,eval_metric='logloss')
t = perf_counter(); model.fit(X_train,y_train); elapsed = perf_counter()-t
results.append(['XGBoost',elapsed,*metrics(model)])
results = pd.DataFrame(results,columns=['Модель','Время, с','Accuracy','Precision','Recall','F1','ROC AUC'])
print('Лучшие ручные параметры XGBoost:', n,d,lr)
print(results.round(4).to_string(index=False))
print('Лучшая по F1:',results.loc[results.F1.idxmax(),'Модель'])
print('Быстрее обучается:',results.loc[results['Время, с'].idxmin(),'Модель'])
