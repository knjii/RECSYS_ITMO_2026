# K-means Clustering

Document ID: g19_kmeans_clustering
Knowledge base: global
Topic: clustering
Source: scikit-learn User Guide
Source URL: https://scikit-learn.org/stable/modules/clustering.html#k-means
Keywords: k-means, clustering, unsupervised learning, centroid, inertia, cluster

## Краткое содержание
K-means это unsupervised learning algorithm для разбиения объектов на clusters. Он ищет centroids и назначает каждый объект ближайшему centroid. Цель состоит в минимизации inertia: суммы расстояний объектов до центров своих clusters.

## Ключевые идеи
- K задает число clusters заранее.
- Centroid является средним положением объектов внутри cluster.
- Алгоритм итеративно чередует assignment и update центров.
- Результат чувствителен к scaling features и начальному положению centroids.

## Какие вопросы закрывает
- Что такое clustering без labels?
- Как работает K-means?
- Что означает inertia?
