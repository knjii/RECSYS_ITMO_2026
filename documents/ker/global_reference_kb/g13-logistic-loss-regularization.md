# Logistic Regression: Loss and Regularization

Document ID: g13_logistic_loss_regularization
Knowledge base: global
Topic: classification_loss
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/logistic-regression/loss-regularization
Keywords: log loss, cross entropy, logistic loss, classification loss, regularization, probability calibration

## Краткое содержание
Для classification обычно используют log loss, а не mean squared error. Log loss сильно штрафует уверенные неправильные probability predictions. Regularization может применяться и к logistic regression, чтобы снизить overfitting.

## Ключевые идеи
- Log loss оценивает качество predicted probabilities.
- Уверенная ошибка получает большой penalty.
- MSE хуже соответствует вероятностной природе binary classification.
- Regularization ограничивает слишком большие weights.

## Какие вопросы закрывает
- Почему для classification используют log loss?
- Чем log loss отличается от MSE?
- Как regularization применяется в logistic regression?
