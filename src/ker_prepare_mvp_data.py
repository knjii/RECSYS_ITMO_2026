from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from ker_config import KerConfig
from utils import get_logger


logger = get_logger("ker_prepare_mvp_data")


@dataclass(frozen=True)
class KerDocSpec:
    doc_id: str
    kb: str
    title: str
    source_name: str
    source_url: str
    topic: str
    keywords: str
    summary: str
    key_points: tuple[str, ...]
    answers: tuple[str, ...]

    @property
    def filename(self) -> str:
        safe = self.doc_id.lower().replace("_", "-")
        return f"{safe}.md"


GOOGLE_CC = "Google Machine Learning Crash Course"
SKLEARN = "scikit-learn User Guide"


DOCS: tuple[KerDocSpec, ...] = (
    KerDocSpec(
        doc_id="l01_ml_intro",
        kb="local",
        title="Introduction to Machine Learning",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/intro-to-ml",
        topic="ml_foundations",
        keywords="machine learning, supervised learning, model, features, labels, examples, training",
        summary=(
            "Машинное обучение (machine learning) рассматривает модель как функцию, "
            "которая находит закономерности в данных и затем делает prediction для новых examples. "
            "В supervised learning обучающие данные содержат features и labels. Feature описывает объект, "
            "а label является целевой величиной, которую модель должна предсказывать."
        ),
        key_points=(
            "Dataset состоит из examples; каждый example содержит признаки и иногда целевую метку.",
            "Training означает подбор параметров модели по обучающим данным.",
            "Inference означает применение обученной модели к новым данным.",
            "Качество модели оценивают не по запоминанию train data, а по generalization.",
        ),
        answers=(
            "Что такое ML, model, feature, label и example?",
            "Чем training отличается от inference?",
            "Почему модели нужны данные и целевая переменная?",
        ),
    ),
    KerDocSpec(
        doc_id="l02_linear_regression",
        kb="local",
        title="Linear Regression",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/linear-regression",
        topic="linear_regression",
        keywords="linear regression, regression, weight, bias, prediction, y equals wx plus b",
        summary=(
            "Linear regression используется для предсказания числового значения. "
            "Модель строит prediction как взвешенную сумму признаков: веса (weights) показывают вклад features, "
            "а bias задает базовый сдвиг. Для одного признака это часто записывают как y = w x + b."
        ),
        key_points=(
            "Regression решает задачу предсказания непрерывного numeric label.",
            "Weight управляет наклоном линейной зависимости, bias сдвигает линию.",
            "После обучения модель применяет найденные параметры к новым examples.",
            "Линейная модель проста, интерпретируема и полезна как baseline.",
        ),
        answers=(
            "Как линейная регрессия делает prediction?",
            "Что означают weight и bias?",
            "Почему linear regression подходит для числовых labels?",
        ),
    ),
    KerDocSpec(
        doc_id="l03_linear_regression_loss",
        kb="local",
        title="Linear Regression: Loss",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/linear-regression/loss",
        topic="linear_regression_loss",
        keywords="loss, mean squared error, mse, residual, error, regression loss",
        summary=(
            "Loss измеряет, насколько prediction отличается от true label. "
            "В linear regression часто используют squared loss и mean squared error (MSE). "
            "Если ошибка большая, квадрат ошибки делает вклад особенно заметным, поэтому модель сильнее штрафуется."
        ),
        key_points=(
            "Residual это разность между prediction и label.",
            "Squared loss делает все ошибки положительными и усиливает крупные промахи.",
            "Mean squared error усредняет squared loss по examples.",
            "Цель обучения регрессии состоит в минимизации loss.",
        ),
        answers=(
            "Что такое loss function?",
            "Зачем нужен MSE в regression?",
            "Почему большие ошибки штрафуются сильнее?",
        ),
    ),
    KerDocSpec(
        doc_id="l04_gradient_descent",
        kb="local",
        title="Linear Regression: Gradient Descent",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/linear-regression/gradient-descent",
        topic="optimization",
        keywords="gradient descent, gradient, optimization, weights, bias, global minimum, learning",
        summary=(
            "Gradient descent это итеративный algorithm optimization. "
            "Он обновляет weights и bias в направлении, которое уменьшает loss. "
            "Для линейной регрессии поверхность loss обычно convex, поэтому движение по negative gradient ведет к минимуму."
        ),
        key_points=(
            "На каждом шаге вычисляется gradient loss по параметрам модели.",
            "Параметры меняются в сторону отрицательного gradient.",
            "Итерации продолжаются, пока loss перестает существенно улучшаться.",
            "В linear regression convex loss помогает избежать плохих локальных минимумов.",
        ),
        answers=(
            "Как gradient descent подбирает веса?",
            "Что значит двигаться против gradient?",
            "Почему convex loss важен для linear regression?",
        ),
    ),
    KerDocSpec(
        doc_id="l05_linear_hyperparameters",
        kb="local",
        title="Linear Regression: Hyperparameters",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/linear-regression/hyperparameters",
        topic="training_hyperparameters",
        keywords="hyperparameter, learning rate, batch size, epoch, stochastic gradient descent, sgd",
        summary=(
            "Hyperparameters задаются до обучения и управляют процессом training. "
            "Learning rate определяет размер шага gradient descent, batch size задает количество examples перед обновлением параметров, "
            "а epoch означает проход по обучающему набору."
        ),
        key_points=(
            "Слишком большой learning rate может вызвать нестабильность loss.",
            "Слишком маленький learning rate замедляет обучение.",
            "Batch size влияет на шумность и скорость обновлений.",
            "Hyperparameters подбирают экспериментально по validation quality.",
        ),
        answers=(
            "Что такое learning rate?",
            "Зачем нужен batch size?",
            "Почему hyperparameters не обучаются напрямую как weights?",
        ),
    ),
    KerDocSpec(
        doc_id="l06_numerical_data_intro",
        kb="local",
        title="Working with Numerical Data: Introduction",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/numerical-data",
        topic="numerical_features",
        keywords="numerical data, numeric feature, feature engineering, raw value, scale",
        summary=(
            "Numerical data представляет признаки числами: возраст, цена, расстояние, количество событий. "
            "Перед обучением важно понять диапазон, пропуски, выбросы и смысл единиц измерения. "
            "Даже простая linear model может работать плохо, если numeric features подготовлены неаккуратно."
        ),
        key_points=(
            "Числовой feature должен быть сопоставим с тем, что модель может использовать.",
            "Outliers и разные масштабы признаков могут искажать обучение.",
            "Feature engineering может включать clipping, bucketing и scaling.",
            "Качество данных часто важнее выбора сложной модели.",
        ),
        answers=(
            "Что такое numerical feature?",
            "Почему масштаб признаков влияет на обучение?",
            "Какие проблемы бывают у числовых данных?",
        ),
    ),
    KerDocSpec(
        doc_id="l07_normalization",
        kb="local",
        title="Numerical Data: Normalization",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/numerical-data/normalization",
        topic="normalization",
        keywords="normalization, scaling, z-score, min-max scaling, clipping, numerical feature",
        summary=(
            "Normalization приводит numeric features к более удобному масштабу. "
            "Z-score normalization вычитает среднее и делит на standard deviation. "
            "Min-max scaling переносит значения в фиксированный диапазон. Это помогает optimization, особенно когда признаки имеют разные единицы."
        ),
        key_points=(
            "Scaling делает признаки сопоставимыми по масштабу.",
            "Z-score полезен, когда распределение примерно стабильно.",
            "Clipping ограничивает влияние extreme outliers.",
            "Параметры normalization считают на train data и применяют к validation/test.",
        ),
        answers=(
            "Что такое z-score?",
            "Зачем нормализовать numerical data?",
            "Чем scaling отличается от clipping?",
        ),
    ),
    KerDocSpec(
        doc_id="l08_generalization_overfitting_intro",
        kb="local",
        title="Datasets, Generalization, and Overfitting: Introduction",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/overfitting/overfitting",
        topic="generalization",
        keywords="dataset, generalization, overfitting, training data, validation, test data",
        summary=(
            "Generalization означает способность модели хорошо работать на новых данных, а не только на train set. "
            "Overfitting возникает, когда модель слишком точно подстроилась под обучающие examples и хуже переносит знания на unseen examples."
        ),
        key_points=(
            "Низкий train loss сам по себе не доказывает хорошее качество модели.",
            "Validation data помогает заметить переобучение во время разработки.",
            "Test data используют для финальной независимой оценки.",
            "Баланс между underfitting и overfitting является центральной задачей ML.",
        ),
        answers=(
            "Что такое generalization?",
            "Почему overfitting опасен?",
            "Зачем нужна validation выборка?",
        ),
    ),
    KerDocSpec(
        doc_id="l09_dataset_split",
        kb="local",
        title="Datasets: Dividing the Original Dataset",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets",
        topic="dataset_split",
        keywords="train validation test split, dataset split, holdout, leakage, evaluation",
        summary=(
            "Original dataset обычно делят на train, validation и test. "
            "Train используется для обучения параметров, validation для выбора подхода и hyperparameters, "
            "а test оставляют для итоговой проверки. Data leakage нарушает честность оценки."
        ),
        key_points=(
            "Train split не должен содержать информацию из test split.",
            "Validation помогает сравнивать настройки без подглядывания в test.",
            "Test нужен как финальная оценка после выбора модели.",
            "Разделение должно учитывать временную структуру или группы, если они есть.",
        ),
        answers=(
            "Чем train отличается от validation и test?",
            "Что такое data leakage?",
            "Почему нельзя постоянно оптимизироваться по test set?",
        ),
    ),
    KerDocSpec(
        doc_id="l10_l2_regularization",
        kb="local",
        title="Overfitting: L2 Regularization",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/overfitting/regularization",
        topic="regularization",
        keywords="l2 regularization, regularization, overfitting, weight penalty, lambda, model complexity",
        summary=(
            "L2 regularization добавляет к loss штраф за большие weights. "
            "Это снижает model complexity и помогает бороться с overfitting. "
            "Коэффициент lambda управляет силой штрафа: больше lambda обычно делает модель проще."
        ),
        key_points=(
            "Regularization не заменяет хорошие данные, но уменьшает склонность к переобучению.",
            "L2 penalizes large weights and encourages smoother solutions.",
            "Слишком сильный штраф может привести к underfitting.",
            "Силу regularization подбирают по validation quality.",
        ),
        answers=(
            "Как L2 помогает против overfitting?",
            "Что делает lambda?",
            "Почему большие weights могут быть проблемой?",
        ),
    ),
    KerDocSpec(
        doc_id="g11_logistic_regression_intro",
        kb="global",
        title="Logistic Regression: Introduction",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/logistic-regression",
        topic="logistic_regression",
        keywords="logistic regression, classification, sigmoid, probability, binary class, linear model",
        summary=(
            "Logistic regression решает classification, хотя использует линейную комбинацию признаков. "
            "Вместо прямого числового prediction модель преобразует score через sigmoid и получает probability класса. "
            "Это делает модель удобной для binary classification."
        ),
        key_points=(
            "Linear regression предсказывает число, logistic regression оценивает probability класса.",
            "Sigmoid сжимает любое число в диапазон от 0 до 1.",
            "Для решения класса probability сравнивают с threshold.",
            "Модель остается интерпретируемой и часто служит baseline для classification.",
        ),
        answers=(
            "Почему для classification нужна logistic regression?",
            "Чем logistic regression отличается от linear regression?",
            "Как probability превращается в class label?",
        ),
    ),
    KerDocSpec(
        doc_id="g12_logistic_probability",
        kb="global",
        title="Logistic Regression: Calculating a Probability",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/logistic-regression/sigmoid-function",
        topic="logistic_probability",
        keywords="sigmoid, probability, logit, odds, logistic regression output, class probability",
        summary=(
            "Probability в logistic regression получается из raw score, который часто называют logit. "
            "Sigmoid function преобразует logit в значение между 0 и 1. "
            "Чем выше logit, тем ближе probability к 1; чем ниже, тем ближе к 0."
        ),
        key_points=(
            "Sigmoid задает гладкое преобразование score в probability.",
            "Output модели можно интерпретировать как уверенность в positive class.",
            "Порог threshold решает, когда probability считать положительным классом.",
            "Изменение threshold меняет trade-off между false positives и false negatives.",
        ),
        answers=(
            "Что делает sigmoid?",
            "Что означает probability positive class?",
            "Как threshold влияет на classification decision?",
        ),
    ),
    KerDocSpec(
        doc_id="g13_logistic_loss_regularization",
        kb="global",
        title="Logistic Regression: Loss and Regularization",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/logistic-regression/loss-regularization",
        topic="classification_loss",
        keywords="log loss, cross entropy, logistic loss, classification loss, regularization, probability calibration",
        summary=(
            "Для classification обычно используют log loss, а не mean squared error. "
            "Log loss сильно штрафует уверенные неправильные probability predictions. "
            "Regularization может применяться и к logistic regression, чтобы снизить overfitting."
        ),
        key_points=(
            "Log loss оценивает качество predicted probabilities.",
            "Уверенная ошибка получает большой penalty.",
            "MSE хуже соответствует вероятностной природе binary classification.",
            "Regularization ограничивает слишком большие weights.",
        ),
        answers=(
            "Почему для classification используют log loss?",
            "Чем log loss отличается от MSE?",
            "Как regularization применяется в logistic regression?",
        ),
    ),
    KerDocSpec(
        doc_id="g14_classification_intro",
        kb="global",
        title="Classification: Introduction",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/classification",
        topic="classification",
        keywords="classification, binary classification, positive class, negative class, class label",
        summary=(
            "Classification предсказывает дискретный class label. "
            "В binary classification есть positive и negative class. "
            "Модель может выдавать probability, а затем система выбирает label через threshold."
        ),
        key_points=(
            "Classification отличается от regression типом целевой переменной.",
            "Class label является категорией, а не непрерывным числом.",
            "Binary classification имеет два класса, multiclass больше двух.",
            "Выбор threshold важен для практического поведения модели.",
        ),
        answers=(
            "Что такое binary classification?",
            "Чем class label отличается от numeric label?",
            "Почему threshold нужен после probability?",
        ),
    ),
    KerDocSpec(
        doc_id="g15_thresholds_confusion_matrix",
        kb="global",
        title="Classification: Thresholds and Confusion Matrix",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/classification/thresholding",
        topic="confusion_matrix",
        keywords="classification threshold, confusion matrix, true positive, false positive, true negative, false negative",
        summary=(
            "Classification threshold переводит probability в class label. "
            "Confusion matrix показывает четыре исхода: true positive, false positive, true negative и false negative. "
            "Эта таблица помогает понять типы ошибок модели."
        ),
        key_points=(
            "True positive означает корректно найденный positive class.",
            "False positive означает ложную тревогу.",
            "False negative означает пропущенный positive case.",
            "Сдвиг threshold меняет количество FP и FN.",
        ),
        answers=(
            "Что такое confusion matrix?",
            "Чем FP отличается от FN?",
            "Как threshold влияет на ошибки классификации?",
        ),
    ),
    KerDocSpec(
        doc_id="g16_precision_recall_f1",
        kb="global",
        title="Classification: Accuracy, Precision, Recall, F1",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall",
        topic="classification_metrics",
        keywords="accuracy, precision, recall, f1 score, classification metrics, imbalanced data",
        summary=(
            "Accuracy показывает долю правильных predictions, но может быть обманчивой на imbalanced data. "
            "Precision отвечает, какая доля positive predictions верна. "
            "Recall отвечает, какая доля реальных positives найдена. F1 score объединяет precision и recall."
        ),
        key_points=(
            "Precision важна, когда false positives дороги.",
            "Recall важен, когда false negatives дороги.",
            "F1 полезен, когда нужен баланс precision и recall.",
            "Accuracy плохо отражает качество при сильном class imbalance.",
        ),
        answers=(
            "Что такое precision, recall и F1?",
            "Почему accuracy может вводить в заблуждение?",
            "Когда важнее precision, а когда recall?",
        ),
    ),
    KerDocSpec(
        doc_id="g17_roc_auc",
        kb="global",
        title="Classification: ROC and AUC",
        source_name=GOOGLE_CC,
        source_url="https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc",
        topic="roc_auc",
        keywords="roc curve, auc, true positive rate, false positive rate, threshold, classification evaluation",
        summary=(
            "ROC curve показывает качество binary classifier при разных thresholds. "
            "Она сравнивает true positive rate и false positive rate. "
            "AUC суммирует качество по всем thresholds: чем ближе к 1, тем лучше разделение классов."
        ),
        key_points=(
            "ROC анализирует поведение модели при изменении threshold.",
            "TPR связан с recall, FPR показывает долю ложных срабатываний среди negatives.",
            "AUC не выбирает конкретный threshold, а оценивает ранжирование.",
            "ROC-AUC полезен для сравнения моделей, но не заменяет бизнес-метрику.",
        ),
        answers=(
            "Что показывает ROC curve?",
            "Как интерпретировать AUC?",
            "Почему ROC строят для разных thresholds?",
        ),
    ),
    KerDocSpec(
        doc_id="g18_decision_trees",
        kb="global",
        title="Decision Trees",
        source_name=SKLEARN,
        source_url="https://scikit-learn.org/stable/modules/tree.html",
        topic="decision_trees",
        keywords=(
            "decision tree, cart, classification, regression, non-linear model, split, leaf node, "
            "нелинейная модель, нелинейная зависимость, if-then rules, правила"
        ),
        summary=(
            "Decision tree это supervised learning model для classification и regression. "
            "Она рекурсивно делит feature space по условиям if-then, создавая internal split nodes и leaf nodes. "
            "Деревья умеют моделировать nonlinear dependencies и нелинейные зависимости без явного задания формулы."
        ),
        key_points=(
            "Tree split выбирает признак и порог, чтобы улучшить чистоту узлов.",
            "Leaf node хранит prediction: class или numeric value.",
            "Глубокие деревья легко overfit, поэтому используют ограничения depth и leaf size.",
            "Decision trees интерпретируемы, но нестабильны к малым изменениям данных.",
        ),
        answers=(
            "Когда linear model недостаточна?",
            "Как decision tree делает prediction?",
            "Почему деревья решений могут переобучаться?",
        ),
    ),
    KerDocSpec(
        doc_id="g19_kmeans_clustering",
        kb="global",
        title="K-means Clustering",
        source_name=SKLEARN,
        source_url="https://scikit-learn.org/stable/modules/clustering.html#k-means",
        topic="clustering",
        keywords="k-means, clustering, unsupervised learning, centroid, inertia, cluster",
        summary=(
            "K-means это unsupervised learning algorithm для разбиения объектов на clusters. "
            "Он ищет centroids и назначает каждый объект ближайшему centroid. "
            "Цель состоит в минимизации inertia: суммы расстояний объектов до центров своих clusters."
        ),
        key_points=(
            "K задает число clusters заранее.",
            "Centroid является средним положением объектов внутри cluster.",
            "Алгоритм итеративно чередует assignment и update центров.",
            "Результат чувствителен к scaling features и начальному положению centroids.",
        ),
        answers=(
            "Что такое clustering без labels?",
            "Как работает K-means?",
            "Что означает inertia?",
        ),
    ),
    KerDocSpec(
        doc_id="g20_pca_decomposition",
        kb="global",
        title="PCA / Decomposition",
        source_name=SKLEARN,
        source_url="https://scikit-learn.org/stable/modules/decomposition.html#pca",
        topic="dimensionality_reduction",
        keywords="pca, principal component analysis, decomposition, dimensionality reduction, variance, orthogonal components",
        summary=(
            "PCA (Principal Component Analysis) снижает dimensionality, представляя данные через orthogonal components. "
            "Первые principal components объясняют максимум variance. "
            "Метод полезен для сжатия признаков, визуализации и предварительной обработки перед другими algorithms."
        ),
        key_points=(
            "PCA строит новые признаки как направления максимальной variance.",
            "Components ортогональны друг другу.",
            "Снижение размерности может уменьшить шум и ускорить модели.",
            "Перед PCA часто применяют scaling, иначе признаки с большим масштабом доминируют.",
        ),
        answers=(
            "Что делает PCA?",
            "Что значит explained variance?",
            "Зачем снижать размерность данных?",
        ),
    ),
)


USERS = (
    ("u_student_01", "Regression-focused student"),
    ("u_student_02", "Classification beginner"),
    ("u_student_03", "Metrics-focused student"),
    ("u_student_04", "Unsupervised learning student"),
    ("u_student_05", "Applied ML student"),
)


INTERACTIONS = (
    ("u_student_01", "l02_linear_regression", "view", "1.0"),
    ("u_student_01", "l03_linear_regression_loss", "view", "1.0"),
    ("u_student_01", "l04_gradient_descent", "view", "1.0"),
    ("u_student_02", "l01_ml_intro", "view", "1.0"),
    ("u_student_02", "g11_logistic_regression_intro", "accepted", "2.0"),
    ("u_student_02", "g12_logistic_probability", "accepted", "1.8"),
    ("u_student_03", "g15_thresholds_confusion_matrix", "accepted", "1.8"),
    ("u_student_03", "g16_precision_recall_f1", "accepted", "2.0"),
    ("u_student_03", "g17_roc_auc", "accepted", "1.7"),
    ("u_student_04", "g19_kmeans_clustering", "accepted", "2.0"),
    ("u_student_04", "g20_pca_decomposition", "accepted", "1.7"),
    ("u_student_05", "l07_normalization", "view", "1.0"),
    ("u_student_05", "g18_decision_trees", "accepted", "1.6"),
    ("u_student_05", "g20_pca_decomposition", "accepted", "1.5"),
)


EVAL_QUERIES = (
    ("q01", "u_student_01", "Как linear regression использует weight и bias?", "", "covered_linear_regression"),
    ("q02", "u_student_01", "Зачем нужен MSE loss в регрессии?", "", "covered_loss"),
    ("q03", "u_student_01", "Как gradient descent подбирает веса модели?", "", "covered_optimization"),
    ("q04", "u_student_05", "Что такое z-score normalization?", "", "covered_normalization"),
    (
        "q05",
        "u_student_01",
        "Почему для бинарной классификации нужна logistic regression, а не linear regression?",
        "g11_logistic_regression_intro|g12_logistic_probability",
        "gap_logistic_regression",
    ),
    (
        "q06",
        "u_student_02",
        "Как sigmoid превращает output модели в probability класса?",
        "g12_logistic_probability",
        "gap_sigmoid",
    ),
    (
        "q07",
        "u_student_02",
        "Почему для classification используют log loss вместо MSE?",
        "g13_logistic_loss_regularization",
        "gap_classification_loss",
    ),
    (
        "q08",
        "u_student_03",
        "Чем отличаются true positive, false positive и false negative?",
        "g15_thresholds_confusion_matrix",
        "gap_confusion_matrix",
    ),
    (
        "q09",
        "u_student_03",
        "Что такое precision, recall и F1 score?",
        "g16_precision_recall_f1",
        "gap_f1",
    ),
    (
        "q10",
        "u_student_03",
        "Как ROC-AUC оценивает классификатор при разных thresholds?",
        "g17_roc_auc",
        "gap_roc_auc",
    ),
    (
        "q11",
        "u_student_05",
        "Какая модель подойдет для нелинейной зависимости и if-then правил?",
        "g18_decision_trees",
        "gap_decision_tree",
    ),
    (
        "q12",
        "u_student_04",
        "Как K-means группирует объекты без labels и что такое inertia?",
        "g19_kmeans_clustering",
        "gap_kmeans",
    ),
    (
        "q13",
        "u_student_04",
        "Зачем нужен PCA для снижения размерности и explained variance?",
        "g20_pca_decomposition",
        "gap_pca",
    ),
)


USER_TEST_EVENTS = (
    ("u_student_02", "q05", "g11_logistic_regression_intro", "1", "5", "4", "7"),
    ("u_student_02", "q06", "g12_logistic_probability", "1", "4", "5", "8"),
    ("u_student_03", "q09", "g16_precision_recall_f1", "1", "5", "3", "7"),
    ("u_student_03", "q10", "g17_roc_auc", "0", "3", "5", "6"),
    ("u_student_04", "q12", "g19_kmeans_clustering", "1", "4", "4", "7"),
    ("u_student_04", "q13", "g20_pca_decomposition", "1", "5", "4", "8"),
)


def _render_doc(spec: KerDocSpec) -> str:
    key_points = "\n".join(f"- {item}" for item in spec.key_points)
    answers = "\n".join(f"- {item}" for item in spec.answers)
    return f"""# {spec.title}

Document ID: {spec.doc_id}
Knowledge base: {spec.kb}
Topic: {spec.topic}
Source: {spec.source_name}
Source URL: {spec.source_url}
Keywords: {spec.keywords}

## Краткое содержание
{spec.summary}

## Ключевые идеи
{key_points}

## Какие вопросы закрывает
{answers}
"""


def _write_csv(path: Path, headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def prepare_mvp_data(config: KerConfig, *, overwrite: bool = False) -> dict[str, int]:
    paths = config.paths
    for directory in (
        paths.local_kb_dir,
        paths.global_kb_dir,
        paths.mock_recsys_dir,
        paths.empty_pdf_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    written_docs = 0
    for spec in DOCS:
        target_dir = paths.local_kb_dir if spec.kb == "local" else paths.global_kb_dir
        target = target_dir / spec.filename
        if target.exists() and not overwrite:
            continue
        target.write_text(_render_doc(spec), encoding="utf-8")
        written_docs += 1

    item_rows = tuple(
        (
            spec.doc_id,
            spec.kb,
            spec.title,
            spec.topic,
            spec.keywords,
            spec.source_name,
            spec.source_url,
        )
        for spec in DOCS
    )
    _write_csv(paths.mock_recsys_dir / "users.csv", ("user_id", "profile"), USERS)
    _write_csv(
        paths.mock_recsys_dir / "items.csv",
        ("doc_id", "kb", "title", "topic", "keywords", "source_name", "source_url"),
        item_rows,
    )
    _write_csv(
        paths.mock_recsys_dir / "interactions.csv",
        ("user_id", "doc_id", "event", "weight"),
        INTERACTIONS,
    )
    _write_csv(
        paths.eval_queries_path,
        ("query_id", "user_id", "question", "expected_global_doc_ids", "scenario"),
        EVAL_QUERIES,
    )
    _write_csv(
        paths.user_test_events_path,
        (
            "user_id",
            "query_id",
            "recommended_doc_id",
            "accepted",
            "usefulness_score",
            "pre_test_score",
            "post_test_score",
        ),
        USER_TEST_EVENTS,
    )

    return {
        "documents_total": len(DOCS),
        "documents_written": written_docs,
        "local_documents": sum(1 for doc in DOCS if doc.kb == "local"),
        "global_documents": sum(1 for doc in DOCS if doc.kb == "global"),
        "mock_csv_files": 3,
        "eval_csv_files": 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create KER MVP Markdown documents and mock CSV data.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated files.")
    args = parser.parse_args()

    stats = prepare_mvp_data(KerConfig(), overwrite=bool(args.overwrite))
    logger.info("KER MVP data prepared: %s", stats)


if __name__ == "__main__":
    main()
