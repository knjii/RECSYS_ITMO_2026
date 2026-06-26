# Linear Regression: Hyperparameters

Document ID: l05_linear_hyperparameters
Knowledge base: local
Topic: training_hyperparameters
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/linear-regression/hyperparameters
Keywords: hyperparameter, learning rate, batch size, epoch, stochastic gradient descent, sgd

## Краткое содержание
Hyperparameters задаются до обучения и управляют процессом training. Learning rate определяет размер шага gradient descent, batch size задает количество examples перед обновлением параметров, а epoch означает проход по обучающему набору.

## Ключевые идеи
- Слишком большой learning rate может вызвать нестабильность loss.
- Слишком маленький learning rate замедляет обучение.
- Batch size влияет на шумность и скорость обновлений.
- Hyperparameters подбирают экспериментально по validation quality.

## Какие вопросы закрывает
- Что такое learning rate?
- Зачем нужен batch size?
- Почему hyperparameters не обучаются напрямую как weights?
