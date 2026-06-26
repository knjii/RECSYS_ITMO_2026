# Overfitting: L2 Regularization

Document ID: l10_l2_regularization
Knowledge base: local
Topic: regularization
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/overfitting/regularization
Keywords: l2 regularization, regularization, overfitting, weight penalty, lambda, model complexity

## Краткое содержание
L2 regularization добавляет к loss штраф за большие weights. Это снижает model complexity и помогает бороться с overfitting. Коэффициент lambda управляет силой штрафа: больше lambda обычно делает модель проще.

## Ключевые идеи
- Regularization не заменяет хорошие данные, но уменьшает склонность к переобучению.
- L2 penalizes large weights and encourages smoother solutions.
- Слишком сильный штраф может привести к underfitting.
- Силу regularization подбирают по validation quality.

## Какие вопросы закрывает
- Как L2 помогает против overfitting?
- Что делает lambda?
- Почему большие weights могут быть проблемой?
