"""Train-only text features and model heads, selected by dev validation."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def question_patterns(texts):
    interrogatives = ("who", "what", "when", "where", "which", "why", "how", "is", "did", "are", "does", "was")
    links = (" and ", " both ", " before ", " after ", " earlier ", " later ", " more ", " or ", " than ", " same ")
    features = []
    for text in texts:
        words = text.casefold().split()
        phrase = " " + " ".join(words) + " "
        features.append([np.log1p(len(words)), np.log1p(len(text)),
                         *[int(bool(words) and words[0] == word) for word in interrogatives],
                         *[int(link in phrase) for link in links]])
    return np.asarray(features)


def make_features():
    from sklearn.pipeline import make_pipeline
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=20_000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=20_000)),
        ("patterns", make_pipeline(FunctionTransformer(question_patterns), StandardScaler(with_mean=False))),
    ])


def target_class(em, rows, config):
    default = np.array([1 if row["dataset"] in config["single_hop"] else 2 for row in rows])
    return np.where(em.any(axis=1), em.argmax(axis=1), default)


def logistic(x, y, strength, seed):
    return LogisticRegression(C=strength, solver="lbfgs", max_iter=1000, random_state=seed).fit(x, y)


def binary_prob(head, x):
    return (head.predict_proba(x)[:, 1] if hasattr(head, "predict_proba")
            else np.full(x.shape[0], head))


def ridge(x, values, alpha):
    return Ridge(alpha=alpha, solver="lsqr", tol=1e-7).fit(x, values)


@dataclass
class RewardAtWeight:
    coefficients: np.ndarray
    intercepts: np.ndarray
    weight: float

    def predict(self, x):
        predicted = np.asarray(x @ self.coefficients) + self.intercepts
        return predicted[:, :3] - self.weight * predicted[:, 3:]


def fit_reward_grid(x, em, steps, weights):
    # Ridge with a fixed design, alpha=1 and intercept is linear in its targets.
    # Solve the centered dual system once for all six columns, then evaluate
    # the exact solution for each target EM - lambda * steps.
    target = np.column_stack((em, steps))
    means = np.asarray(x.mean(axis=0)).ravel()
    kernel = (x @ x.T).toarray()
    rows = kernel.mean(axis=1)
    kernel -= rows[:, None]
    kernel -= rows
    kernel += rows.mean()
    kernel.flat[::len(kernel) + 1] += 1.0
    target_mean = target.mean(axis=0)
    dual = cho_solve(cho_factor(kernel, overwrite_a=True), target - target_mean)
    coefficients = np.asarray(x.T @ dual) - means[:, None] * dual.sum(axis=0)
    intercepts = target_mean - means @ coefficients
    return {float(weight): RewardAtWeight(coefficients, intercepts, float(weight)) for weight in weights}


@dataclass
class Heads:
    features: object
    complexity: object
    temperature: float
    em_heads: list
    c_head: object
    c_range: tuple
    class_quality: np.ndarray
    class_cost: np.ndarray
    cost_mean: np.ndarray
    f1_head: object
    reward_heads: dict

    def predict(self, questions):
        x = self.features.transform(questions)
        logits = self.complexity.decision_function(x)
        raw = softmax(logits, axis=1)
        posterior = softmax(logits / self.temperature, axis=1)
        hard = np.eye(3)[raw.argmax(axis=1)]
        n = x.shape[0]
        cost = np.column_stack((np.zeros(n), np.ones(n), np.clip(self.c_head.predict(x), *self.c_range)))
        return {
            "logits": logits, "raw": raw, "posterior": posterior, "hard": hard,
            "direct": np.column_stack([binary_prob(head, x) for head in self.em_heads]),
            "cost": cost, "f1_quality": np.clip(self.f1_head.predict(x), 0, 1),
            "features": x,
        }


def fit_heads(train, validation, yt, yv, config):
    features = make_features()
    x = features.fit_transform([row["question"] for row in train])
    v = features.transform([row["question"] for row in validation])
    em = yt["exact_match"]
    val_em = yv["exact_match"]
    steps = yt["retrieval_steps"]
    labels = target_class(em, train, config)
    val_labels = target_class(val_em, validation, config)
    grid = config["regularization"]
    if set(labels) != {0, 1, 2}:
        raise ValueError("Train split must have three complexity classes")
    cls_models = [logistic(x, labels, alpha, config["seed"]) for alpha in grid]
    cls_scores = [log_loss(val_labels, model.predict_proba(v), labels=[0, 1, 2]) for model in cls_models]
    cls_index = int(np.argmin(cls_scores))
    classifier = cls_models[cls_index]
    logits = classifier.decision_function(v)
    temperature = float(minimize_scalar(
        lambda t: log_loss(val_labels, softmax(logits / t, axis=1), labels=[0, 1, 2]),
        bounds=(0.05, 20), method="bounded",
    ).x)

    em_grids = [
        [logistic(x, em[:, a], alpha, config["seed"]) if np.unique(em[:, a]).size > 1
         else float((em[:, a].sum() + 1) / (len(em) + 2)) for a in range(3)]
        for alpha in grid
    ]
    em_scores = [np.mean([log_loss(val_em[:, a], binary_prob(head, v), labels=[0, 1])
                          for a, head in enumerate(row)]) for row in em_grids]
    em_index = int(np.argmin(em_scores))
    cost_models = [ridge(x, steps[:, 2], alpha) for alpha in grid]
    cost_range = (float(steps[:, 2].min()), float(steps[:, 2].max()))
    c_scores = [np.abs(np.clip(model.predict(v), *cost_range) - yv["retrieval_steps"][:, 2]).mean()
                for model in cost_models]
    c_index = int(np.argmin(c_scores))
    f1_models = [ridge(x, yt["f1"], alpha) for alpha in grid]
    f1_scores = [np.mean((np.clip(model.predict(v), 0, 1) - yv["f1"]) ** 2) for model in f1_models]
    f1_index = int(np.argmin(f1_scores))
    q = np.array([(em[labels == k].sum(axis=0) + 10 * em.mean(axis=0))
                  / (np.sum(labels == k) + 10) for k in range(3)])
    c = np.array([(steps[labels == k].sum(axis=0) + 10 * steps.mean(axis=0))
                  / (np.sum(labels == k) + 10) for k in range(3)])

    grid_spec = config["lambda_log_grid"]
    weights = [0.0, *np.logspace(grid_spec["start"], grid_spec["stop"], grid_spec["count"])]
    rewards = fit_reward_grid(x, em, steps, weights)
    metadata = {
        "classifier_C": grid[cls_index], "em_C": grid[em_index], "cost_alpha": grid[c_index],
        "f1_alpha": grid[f1_index], "temperature": temperature,
        "validation_classifier_nll": [float(a) for a in cls_scores],
        "validation_em_mean_nll": [float(a) for a in em_scores],
        "validation_c_mae": [float(a) for a in c_scores],
        "validation_f1_mse": [float(a) for a in f1_scores],
        "train_class_counts": np.bincount(labels, minlength=3).tolist(),
        "train_class_quality": q.tolist(), "train_class_cost": c.tolist(),
        "c_train_min_max": list(cost_range),
    }
    return Heads(features, classifier, temperature, em_grids[em_index], cost_models[c_index],
                 cost_range, q, c, steps.mean(axis=0), f1_models[f1_index], rewards), metadata
