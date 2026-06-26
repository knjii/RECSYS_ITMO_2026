# Classification: ROC and AUC

Document ID: g17_roc_auc
Knowledge base: global
Topic: roc_auc
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc
Keywords: roc curve, auc, true positive rate, false positive rate, threshold, classification evaluation

## Краткое содержание
ROC curve показывает качество binary classifier при разных thresholds. Она сравнивает true positive rate и false positive rate. AUC суммирует качество по всем thresholds: чем ближе к 1, тем лучше разделение классов.

## Ключевые идеи
- ROC анализирует поведение модели при изменении threshold.
- TPR связан с recall, FPR показывает долю ложных срабатываний среди negatives.
- AUC не выбирает конкретный threshold, а оценивает ранжирование.
- ROC-AUC полезен для сравнения моделей, но не заменяет бизнес-метрику.

## Какие вопросы закрывает
- Что показывает ROC curve?
- Как интерпретировать AUC?
- Почему ROC строят для разных thresholds?
