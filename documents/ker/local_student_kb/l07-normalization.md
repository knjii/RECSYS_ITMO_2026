# Numerical Data: Normalization

Document ID: l07_normalization
Knowledge base: local
Topic: normalization
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/numerical-data/normalization
Keywords: normalization, scaling, z-score, min-max scaling, clipping, numerical feature

## Краткое содержание
Normalization приводит numeric features к более удобному масштабу. Z-score normalization вычитает среднее и делит на standard deviation. Min-max scaling переносит значения в фиксированный диапазон. Это помогает optimization, особенно когда признаки имеют разные единицы.

## Ключевые идеи
- Scaling делает признаки сопоставимыми по масштабу.
- Z-score полезен, когда распределение примерно стабильно.
- Clipping ограничивает влияние extreme outliers.
- Параметры normalization считают на train data и применяют к validation/test.

## Какие вопросы закрывает
- Что такое z-score?
- Зачем нормализовать numerical data?
- Чем scaling отличается от clipping?
