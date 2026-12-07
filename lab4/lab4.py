from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

folder = Path(__file__).resolve().parent

data = pd.read_csv(folder / 'lab4_DS.csv')
X = data.drop(columns='MEDV')
y = data['MEDV']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
print('Размер датасета:', data.shape)
print(data.head())

models = {'Linear Regression': make_pipeline(StandardScaler(), LinearRegression()),
          'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)}
curves = {}
for name, model in models.items():
    sizes, train, val = learning_curve(model, X_train, y_train, cv=cv,
        train_sizes=np.linspace(0.1, 1, 10), scoring='r2', shuffle=True, random_state=42)
    curves[name] = (train.mean(axis=1)[-1], val.mean(axis=1)[-1])
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train.mean(axis=1), 'o-', label='Обучение')
    plt.plot(sizes, val.mean(axis=1), 'o-', label='Валидация')
    plt.axhline(0.85, linestyle='--', color='gray', label='Цель R² = 0.85')
    plt.xlabel('Размер обучающей выборки')
    plt.ylabel('R²')
    plt.title(name)
    plt.legend(); plt.grid(); plt.tight_layout()
    plt.savefig(folder / (name.replace(' ', '_') + '_learning.png'), dpi=150)
    plt.close()
    print(name, ': R2 train = %.3f, validation = %.3f' % curves[name])
    tr, va = curves[name]
    if tr - va > 0.1:
        print('Заметный разрыв между обучением и валидацией: признаки переобучения.')
    elif tr < 0.85 and va < 0.85:
        print('Обе оценки ниже цели: возможное недообучение.')
    else:
        print('Выраженного разрыва нет.')
print('Лучшая модель по валидации:', max(curves, key=lambda n: curves[n][1]))
print('Цель R2 = 0.85 выбрана как ориентир, а не гарантированный результат.')

sizes, train, val = learning_curve(models['Linear Regression'], X_train, y_train, cv=cv,
    train_sizes=np.linspace(0.1, 1, 10), scoring='neg_mean_squared_error', shuffle=True, random_state=42)
plt.figure(figsize=(8, 5))
plt.plot(sizes, -train.mean(axis=1), 'o-', label='Обучение')
plt.plot(sizes, -val.mean(axis=1), 'o-', label='Валидация')
plt.xlabel('Размер обучающей выборки'); plt.ylabel('MSE')
plt.title('Кривая обучения относительно ошибки'); plt.legend(); plt.grid(); plt.tight_layout()
plt.savefig(folder / 'learning_error.png', dpi=150); plt.close()

regressors = {'Linear Regression': (LinearRegression(), {}),
              'Ridge': (Ridge(), {'ridge__alpha': [0.01, 0.1, 1, 10, 100]}),
              'Lasso': (Lasso(max_iter=20000), {'lasso__alpha': [0.001, 0.01, 0.1, 1, 10]}),
              'ElasticNet': (ElasticNet(max_iter=20000), {'elasticnet__alpha': [0.001, 0.01, 0.1, 1], 'elasticnet__l1_ratio': [0.2, 0.5, 0.8]})}
results = []
weights = pd.DataFrame(index=X.columns)
for name, (regressor, params) in regressors.items():
    model = make_pipeline(StandardScaler(), regressor)
    if params:
        search = GridSearchCV(model, params, cv=cv, scoring='neg_mean_squared_error')
        search.fit(X_train, y_train)
        model = search.best_estimator_
        print(name, 'параметры:', search.best_params_)
    else:
        model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    results.append([name, mean_absolute_error(y_test, pred), mse, np.sqrt(mse), r2_score(y_test, pred)])
    weights[name] = model.steps[-1][1].coef_
metrics = pd.DataFrame(results, columns=['Модель', 'MAE', 'MSE', 'RMSE', 'R2'])
print('\nСравнение моделей:\n', metrics.round(4).to_string(index=False))
print('\nКоэффициенты стандартизированных признаков:\n', weights.round(4).to_string())
print('Лучшая модель по RMSE:', metrics.loc[metrics.RMSE.idxmin(), 'Модель'])
print('Наибольшие по модулю коэффициенты:')
for name in weights:
    print(name, ':', ', '.join(weights[name].abs().nlargest(3).index))
print('Нулевые коэффициенты Lasso:', list(weights.index[np.isclose(weights['Lasso'], 0)]))
corr = X_train.corr()
print('\nСильно коррелирующие пары (|r| >= 0.7):')
for i in range(len(corr)):
    for j in range(i):
        if abs(corr.iloc[i,j]) >= 0.7:
            print(corr.index[i], corr.columns[j], round(corr.iloc[i,j], 3))
print('Сильная корреляция указывает на возможную мультиколлинеарность. Ridge стабилизирует веса, Lasso может обнулять их. Коэффициенты показывают вклад в рамках модели, а не причинность.')
weights.plot.bar(figsize=(11, 6)); plt.axhline(0, color='black', linewidth=0.7)
plt.ylabel('Коэффициент'); plt.title('Сравнение весов моделей'); plt.tight_layout()
plt.savefig(folder / 'coefficients.png', dpi=150); plt.close()
