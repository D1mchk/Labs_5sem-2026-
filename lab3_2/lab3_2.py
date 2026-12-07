from pathlib import Path

import os

os.chdir(Path(__file__).resolve().parent)

import matplotlib

matplotlib.use("Agg")

def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)

plot_number = 0

def save_plot():
    global plot_number
    plot_number += 1
    plt.savefig(f"lab3_2_fig{plot_number}.png", dpi=150, bbox_inches="tight")
    plt.close("all")

# # Лабораторная работа №3.2
# ## Метрики бинарной классификации
# Используем те же три набора и разбиения, что и в работе 3.1. Положительный класс — второй сорт в каждой паре либо класс 1 случайной выборки.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
print(iris.target_names)
display(df.head())
df.to_csv("lab3_2_DS.csv", index=False)

datasets = {}
for name, classes in [('setosa / versicolor', [0, 1]), ('versicolor / virginica', [1, 2])]:
    subset = df[df.target.isin(classes)]
    datasets[name] = (subset[iris.feature_names].to_numpy(), (subset.target == classes[1]).astype(int).to_numpy())
X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, n_informative=2, random_state=1, n_clusters_per_class=1)
datasets['Случайная выборка'] = (X, y)
splits = {name: train_test_split(X, y, test_size=0.25, random_state=0, stratify=y) for name, (X, y) in datasets.items()}
pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1], "target": y}).to_csv("lab3_2_random_DS.csv", index=False)

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score, precision_recall_curve, roc_curve, roc_auc_score, average_precision_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
results = []
def evaluate(name, model_name, model, split):
    X_train, X_test, y_train, y_test = split
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, scores)
    fpr, tpr, _ = roc_curve(y_test, scores)
    auc = roc_auc_score(y_test, scores)
    ap = average_precision_score(y_test, scores)
    results.append({'Набор': name, 'Модель': model_name, 'Accuracy': model.score(X_test, y_test), 'Precision': precision_score(y_test, pred, zero_division=0), 'Recall': recall_score(y_test, pred, zero_division=0), 'F1': f1_score(y_test, pred, zero_division=0), 'ROC-AUC': auc, 'AP': ap})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    sns.heatmap(confusion_matrix(y_test, pred, labels=[0, 1]), annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set(xlabel='Предсказание', ylabel='Истинный класс', title='Матрица ошибок')
    axes[1].plot(recall, precision, label=f'AP={ap:.3f}')
    axes[1].set(xlabel='Recall', ylabel='Precision', title='PR-кривая'); axes[1].legend()
    axes[2].plot(fpr, tpr, label=f'AUC={auc:.3f}')
    axes[2].plot([0,1], [0,1], '--'); axes[2].set(xlabel='FPR', ylabel='TPR', title='ROC-кривая'); axes[2].legend()
    fig.suptitle(f'{name} — {model_name}'); plt.tight_layout(); save_plot()

# ## Часть 1. Логистическая регрессия
# Precision — доля верных положительных предсказаний, Recall — доля найденных положительных объектов, F1 — их гармоническое среднее.

for name, split in splits.items():
    evaluate(name, 'LogisticRegression', LogisticRegression(random_state=0), split)
display(pd.DataFrame(results))

# ## Часть 2. SVM и KNN
# Для этих моделей используем стандартизацию признаков, обучаемую только на тренировочной выборке.

for name, split in splits.items():
    evaluate(name, 'SVM', make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)), split)
    evaluate(name, 'KNN', make_pipeline(StandardScaler(), KNeighborsClassifier()), split)
table = pd.DataFrame(results)
display(table.round(3))

# ## Сравнение и вывод
# Основной критерий сравнения — F1. При равенстве F1 отмечаем все лучшие модели.

for name, group in table.groupby('Набор', sort=False):
    best = group[group.F1 == group.F1.max()]
    print(name, ':', ', '.join(best.Модель), f'(F1={best.F1.iloc[0]:.3f})')
summary = table.groupby('Модель')[['Accuracy','Precision','Recall','F1','ROC-AUC','AP']].mean()
display(summary.round(3))
best = summary[summary.F1 == summary.F1.max()]
print('Лучшие по среднему F1:', ', '.join(best.index), f'({best.F1.iloc[0]:.3f})')

# Матрица ошибок показывает типы ошибок, PR-кривая отражает компромисс между точностью и полнотой, ROC-кривая — между долей истинных и ложных положительных решений. Выбор лучшей модели основан на результатах фиксированного тестового разбиения; для более устойчивой оценки нужна кросс-валидация.

table.to_csv("lab3_2_metrics.csv", index=False)
