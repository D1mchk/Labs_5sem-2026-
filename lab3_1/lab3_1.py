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
    plt.savefig(f"lab3_1_fig{plot_number}.png", dpi=150, bbox_inches="tight")
    plt.close("all")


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
df.to_csv("lab3_1_DS.csv", index=False)

# ## Исследование данных

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for i, name in enumerate(iris.target_names):
    part = df[df.target == i]
    for ax, a, b in [(axes[0], 0, 1), (axes[1], 2, 3)]:
        ax.scatter(part.iloc[:, a], part.iloc[:, b], label=name)
        ax.set(xlabel=iris.feature_names[a], ylabel=iris.feature_names[b])
        ax.legend()
plt.tight_layout()
save_plot()
sns.pairplot(df.assign(species=df.target.map(dict(enumerate(iris.target_names)))).drop(columns='target'), hue='species', diag_kind='hist')
save_plot()


datasets = {}
for name, classes in [('setosa / versicolor', [0, 1]), ('versicolor / virginica', [1, 2])]:
    subset = df[df.target.isin(classes)]
    datasets[name] = (subset[iris.feature_names].to_numpy(), (subset.target == classes[1]).astype(int).to_numpy())
X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, n_informative=2, random_state=1, n_clusters_per_class=1)
datasets['Случайная выборка'] = (X, y)
splits = {name: train_test_split(X, y, test_size=0.25, random_state=0, stratify=y) for name, (X, y) in datasets.items()}
pd.DataFrame({"feature_1": X[:, 0], "feature_2": X[:, 1], "target": y}).to_csv("lab3_1_random_DS.csv", index=False)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', s=12)
plt.xlabel('Признак 1'); plt.ylabel('Признак 2'); plt.title('Случайная выборка'); save_plot()


results = []
for name, (X_train, X_test, y_train, y_test) in splits.items():
    clf = LogisticRegression(random_state=0)
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_test)
    results.append({'Набор': name, 'Accuracy': clf.score(X_test, y_test)})
    print(name, ': первые 10 предсказаний', predictions[:10])
display(pd.DataFrame(results))

best = max(results, key=lambda r: r['Accuracy'])
print(f"Наибольшая точность: {best['Набор']} ({best['Accuracy']:.3f}).")
