# Logistic Regression: Calculating a Probability

Document ID: g12_logistic_probability
Knowledge base: global
Topic: logistic_probability
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/logistic-regression/sigmoid-function
Keywords: sigmoid, probability, logit, odds, logistic regression output, class probability

## Краткое содержание
Probability в logistic regression получается из raw score, который часто называют logit. Sigmoid function преобразует logit в значение между 0 и 1. Чем выше logit, тем ближе probability к 1; чем ниже, тем ближе к 0.

## Ключевые идеи
- Sigmoid задает гладкое преобразование score в probability.
- Output модели можно интерпретировать как уверенность в positive class.
- Порог threshold решает, когда probability считать положительным классом.
- Изменение threshold меняет trade-off между false positives и false negatives.

## Какие вопросы закрывает
- Что делает sigmoid?
- Что означает probability positive class?
- Как threshold влияет на classification decision?
