# Decision Trees

Document ID: g18_decision_trees
Knowledge base: global
Topic: decision_trees
Source: scikit-learn User Guide
Source URL: https://scikit-learn.org/stable/modules/tree.html
Keywords: decision tree, cart, classification, regression, non-linear model, split, leaf node, нелинейная модель, нелинейная зависимость, if-then rules, правила

## Краткое содержание
Decision tree это supervised learning model для classification и regression. Она рекурсивно делит feature space по условиям if-then, создавая internal split nodes и leaf nodes. Деревья умеют моделировать nonlinear dependencies и нелинейные зависимости без явного задания формулы.

## Ключевые идеи
- Tree split выбирает признак и порог, чтобы улучшить чистоту узлов.
- Leaf node хранит prediction: class или numeric value.
- Глубокие деревья легко overfit, поэтому используют ограничения depth и leaf size.
- Decision trees интерпретируемы, но нестабильны к малым изменениям данных.

## Какие вопросы закрывает
- Когда linear model недостаточна?
- Как decision tree делает prediction?
- Почему деревья решений могут переобучаться?
