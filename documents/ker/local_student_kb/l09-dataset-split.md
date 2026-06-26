# Datasets: Dividing the Original Dataset

Document ID: l09_dataset_split
Knowledge base: local
Topic: dataset_split
Source: Google Machine Learning Crash Course
Source URL: https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets
Keywords: train validation test split, dataset split, holdout, leakage, evaluation

## Краткое содержание
Original dataset обычно делят на train, validation и test. Train используется для обучения параметров, validation для выбора подхода и hyperparameters, а test оставляют для итоговой проверки. Data leakage нарушает честность оценки.

## Ключевые идеи
- Train split не должен содержать информацию из test split.
- Validation помогает сравнивать настройки без подглядывания в test.
- Test нужен как финальная оценка после выбора модели.
- Разделение должно учитывать временную структуру или группы, если они есть.

## Какие вопросы закрывает
- Чем train отличается от validation и test?
- Что такое data leakage?
- Почему нельзя постоянно оптимизироваться по test set?
