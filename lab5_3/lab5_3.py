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
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from time import perf_counter

model = XGBClassifier(random_state=42,n_jobs=1,eval_metric='logloss')
params = {'n_estimators':[50,75,100,150,200], 'max_depth':[2,3,4,5,6],
          'learning_rate':[0.01,0.03,0.05,0.1,0.2], 'subsample':[0.6,0.8,1.0],
          'colsample_bytree':[0.6,0.8,1.0], 'reg_lambda':[0.1,1,5,10]}
n_iter = 40
search = RandomizedSearchCV(model,params,n_iter=n_iter,cv=cv,scoring='f1',random_state=42,refit=False)
t = perf_counter(); search.fit(X_train,y_train); random_time = perf_counter()-t
print('Random Search:',search.best_params_, 'F1 CV:',search.best_score_,'Время:',random_time)
random_model = model.set_params(**search.best_params_).fit(X_train,y_train)
print('Метрики Random Search:',metrics(random_model))
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK, space_eval
space = {name:hp.choice(name,values) for name,values in params.items()}
def objective(p):
    candidate = XGBClassifier(**p,random_state=42,n_jobs=1,eval_metric='logloss')
    score = cross_val_score(candidate,X_train,y_train,cv=cv,scoring='f1').mean()
    return {'loss':-score,'status':STATUS_OK}
trials = Trials()
t = perf_counter(); best = fmin(objective,space,algo=tpe.suggest,max_evals=n_iter,trials=trials,rstate=np.random.default_rng(42),show_progressbar=False); tpe_time = perf_counter()-t
best = space_eval(space,best)
tpe_score = -min(trials.losses())
tpe_model = XGBClassifier(**best,random_state=42,n_jobs=1,eval_metric='logloss').fit(X_train,y_train)
print('TPE:',best,'F1 CV:',tpe_score,'Время:',tpe_time)
results = pd.DataFrame([['Random Search',random_time,search.best_score_,*metrics(random_model)],['TPE',tpe_time,tpe_score,*metrics(tpe_model)]],columns=['Метод','Время, с','F1 CV','Accuracy','Precision','Recall','F1','ROC AUC'])
print(results.round(4).to_string(index=False))
print(pd.DataFrame([search.best_params_,best],index=['Random Search','TPE']).to_string())
print('Лучший по F1 CV:',results.loc[results['F1 CV'].idxmax(),'Метод'])
print('Быстрее:',results.loc[results['Время, с'].idxmin(),'Метод'])
plt.figure(figsize=(8,5)); plt.plot(np.maximum.accumulate(search.cv_results_['mean_test_score']),label='Random Search'); plt.plot(np.maximum.accumulate(-np.array(trials.losses())),label='TPE'); plt.xlabel('Итерация'); plt.ylabel('Лучший F1 CV'); plt.legend(); plt.grid(); save('optimization')
