# Linear Regression: Loss

Document ID: l03_linear_regression_loss
Knowledge base: local
Topic: linear_regression_loss
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/linear-regression/loss
Keywords: loss, mean squared error, mse, residual, error, regression loss

## Краткое содержание
Loss измеряет, насколько prediction отличается от true label. В linear regression часто используют squared loss и mean squared error (MSE). Если ошибка большая, квадрат ошибки делает вклад особенно заметным, поэтому модель сильнее штрафуется.

## Ключевые идеи
- Residual это разность между prediction и label.
- Squared loss делает все ошибки положительными и усиливает крупные промахи.
- Mean squared error усредняет squared loss по examples.
- Цель обучения регрессии состоит в минимизации loss.

## Какие вопросы закрывает
- Что такое loss function?
- Зачем нужен MSE в regression?
- Почему большие ошибки штрафуются сильнее?
