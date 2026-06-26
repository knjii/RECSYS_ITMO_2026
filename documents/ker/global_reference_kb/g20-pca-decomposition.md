# PCA / Decomposition

Document ID: g20_pca_decomposition
Knowledge base: global
Topic: dimensionality_reduction
Source: scikit-learn User Guide
Source URL: https://scikit-learn.org/stable/modules/decomposition.html#pca
Keywords: pca, principal component analysis, decomposition, dimensionality reduction, variance, orthogonal components

## Краткое содержание
PCA (Principal Component Analysis) снижает dimensionality, представляя данные через orthogonal components. Первые principal components объясняют максимум variance. Метод полезен для сжатия признаков, визуализации и предварительной обработки перед другими algorithms.

## Ключевые идеи
- PCA строит новые признаки как направления максимальной variance.
- Components ортогональны друг другу.
- Снижение размерности может уменьшить шум и ускорить модели.
- Перед PCA часто применяют scaling, иначе признаки с большим масштабом доминируют.

## Какие вопросы закрывает
- Что делает PCA?
- Что значит explained variance?
- Зачем снижать размерность данных?
