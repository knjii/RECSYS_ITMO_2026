# Linear Regression: Gradient Descent

Document ID: l04_gradient_descent
Knowledge base: local
Topic: optimization
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent
Keywords: gradient descent, gradient, optimization, weights, bias, global minimum, learning

## Краткое содержание
Gradient descent это итеративный algorithm optimization. Он обновляет weights и bias в направлении, которое уменьшает loss. Для линейной регрессии поверхность loss обычно convex, поэтому движение по negative gradient ведет к минимуму.

## Ключевые идеи
- На каждом шаге вычисляется gradient loss по параметрам модели.
- Параметры меняются в сторону отрицательного gradient.
- Итерации продолжаются, пока loss перестает существенно улучшаться.
- В linear regression convex loss помогает избежать плохих локальных минимумов.

## Какие вопросы закрывает
- Как gradient descent подбирает веса?
- Что значит двигаться против gradient?
- Почему convex loss важен для linear regression?
