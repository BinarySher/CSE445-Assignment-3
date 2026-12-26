"""Tool registry for the local ReAct agent (CSE 445, Assignment 3, Problem 2).

Baseline tools (Step 3.4): load_dataset_summary, train_sklearn_model, train_pytorch_mlp
Added tools   (Task 2.2):  tune_hyperparameters, reduce_features, train_deep_classifier
Extra tool    (Task 2.3):  compare_models, a paired cross-validation comparison

Every tool returns a JSON string. Problems that the agent can fix (bad names,
bad sizes, diverging loss) are raised as exceptions with a message that states
the valid range; react_agent.py turns them into observations.
"""
import copy
import json
import os
import warnings

# The models are tiny: one BLAS/OpenMP thread each is much faster than many
# threads competing. Must be set before numpy and torch are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

torch.set_num_threads(1)
SEED = 42
DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}


class NaNLossError(RuntimeError):
    """Training diverged: the loss became NaN or infinite."""


# --------------------------------------------------------------------- helpers
def _key(name) -> str:
    return str(name).lower().strip().replace(" ", "_").replace("-", "_")


def _load(dataset_name):
    name = _key(dataset_name)
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Options: {list(DATASETS)}")
    return name, DATASETS[name]()


def _split(data, test_size=0.2):
    if not 0 < float(test_size) < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")
    return train_test_split(data.data, data.target, test_size=float(test_size),
                            random_state=SEED, stratify=data.target)


def _cv(n_splits=5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def _test_metrics(name, y_true, y_pred) -> dict:
    out = {"test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}
    if name == "breast_cancer":  # class 0 is malignant: its recall is the sensitivity
        out["malignant_recall"] = round(float(recall_score(y_true, y_pred, pos_label=0)), 4)
    return out


def _cv_metrics(scores) -> dict:
    return {"cv_mean_accuracy": round(float(np.mean(scores)), 4),
            "cv_std": round(float(np.std(scores, ddof=1)), 4)}


def make_sklearn_model(model_type):
    """Unfitted estimator. Logistic regression is scaled inside a pipeline so that
    lbfgs converges and each CV fold is scaled with its own training statistics."""
    models = {
        "decision_tree": lambda: DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "random_forest": lambda: RandomForestClassifier(n_estimators=50, random_state=SEED),
    }
    key = _key(model_type)
    if key not in models:
        raise ValueError(f"Unsupported model '{model_type}'. Options: {list(models)}")
    return key, models[key]()


# -------------------------------------------------------------- baseline tools
def load_dataset_summary(dataset_name: str) -> str:
    """Load a benchmark dataset and return summary statistics."""
    name, data = _load(dataset_name)
    df = pd.DataFrame(data.data, columns=data.feature_names)
    return json.dumps({
        "dataset": name,
        "n_samples": int(df.shape[0]),
        "n_features": int(df.shape[1]),
        "feature_names": list(map(str, data.feature_names)),
        "classes": {str(n): int(c) for n, c in zip(data.target_names, np.bincount(data.target))},
        "missing_values": int(df.isnull().sum().sum()),
    })


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Hold-out and 5-fold CV scores of decision_tree, logistic_regression or random_forest."""
    name, data = _load(dataset_name)
    key, clf = make_sklearn_model(model_type)
    X_train, X_test, y_train, y_test = _split(data, test_size)
    clf.fit(X_train, y_train)
    scores = cross_val_score(make_sklearn_model(key)[1], data.data, data.target, cv=_cv())
    return json.dumps({"model": key, "dataset": name,
                       **_test_metrics(name, y_test, clf.predict(X_test)),
                       **_cv_metrics(scores)})


def fit_simple_mlp(X, y, hidden_dim=32, epochs=50, lr=0.01, seed=SEED):
    """One hidden layer, full-batch Adam. Returns (model, scaler, final_loss)."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(X)
    X_t = torch.tensor(scaler.transform(X), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    model = nn.Sequential(nn.Linear(X_t.shape[1], hidden_dim), nn.ReLU(),
                          nn.Linear(hidden_dim, len(np.unique(y))))
    criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        _check_loss(loss, epoch, lr)
        loss.backward()
        optimizer.step()
    return model, scaler, loss.item()


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01) -> str:
    """One-hidden-layer PyTorch MLP trained full-batch with Adam."""
    name, data = _load(dataset_name)
    X_train, X_test, y_train, y_test = _split(data)
    model, scaler, loss = fit_simple_mlp(X_train, y_train, int(hidden_dim), int(epochs), float(lr))
    return json.dumps({"framework": "PyTorch", "model": "mlp", "dataset": name,
                       "hidden_dim": int(hidden_dim), "epochs": int(epochs), "lr": float(lr),
                       "final_loss": round(loss, 4),
                       **_test_metrics(name, y_test, predict_torch(model, scaler, X_test))})


# ------------------------------------------------ Task 2.2 (1): hyperparameters
SEARCH_SPACES = {
    "svc": (lambda: make_pipeline(StandardScaler(), SVC(random_state=SEED)), [
        {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10, 100]},
        {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100],
         "svc__gamma": ["scale", 0.001, 0.01, 0.1]},
        {"svc__kernel": ["poly"], "svc__C": [0.1, 1, 10], "svc__degree": [2, 3]},
    ]),
    "decision_tree": (lambda: DecisionTreeClassifier(random_state=SEED), {
        "criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, 6, None],
        "min_samples_leaf": [1, 2, 4, 8]}),
}


def tune_hyperparameters(dataset_name: str, model_type: str = "svc", search_type: str = "grid",
                         cv: int = 5, n_iter: int = 15) -> str:
    """GridSearchCV / RandomizedSearchCV for a (kernel) SVM or a decision tree.

    The search sees only the training split; the test split is scored once.
    """
    name, data = _load(dataset_name)
    key = {"svm": "svc", "kernel_svm": "svc"}.get(_key(model_type), _key(model_type))
    if key not in SEARCH_SPACES:
        raise ValueError(f"Unsupported model '{model_type}'. Options: {list(SEARCH_SPACES)}")
    if _key(search_type) not in ("grid", "random"):
        raise ValueError(f"search_type must be 'grid' or 'random', got '{search_type}'.")
    if not 2 <= int(cv) <= 10:
        raise ValueError(f"cv must be between 2 and 10, got {cv}.")
    X_train, X_test, y_train, y_test = _split(data)
    build, space = SEARCH_SPACES[key]
    common = dict(cv=_cv(int(cv)), scoring="accuracy", n_jobs=4)
    if _key(search_type) == "grid":
        search = GridSearchCV(build(), space, **common)
    else:
        search = RandomizedSearchCV(build(), space, n_iter=int(n_iter), random_state=SEED, **common)
    search.fit(X_train, y_train)
    i = search.best_index_
    scores = [search.cv_results_[f"split{k}_test_score"][i] for k in range(int(cv))]
    return json.dumps({
        "model": key, "dataset": name, "search_type": _key(search_type),
        "candidates": len(search.cv_results_["params"]),
        "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
        **_cv_metrics(scores),
        **_test_metrics(name, y_test, search.predict(X_test))})


# -------------------------------------------- Task 2.2 (2): feature reduction
def reduce_features(dataset_name: str, method: str = "pca", n_components: int = 2,
                    direction: str = "forward") -> str:
    """PCA or sequential feature selection, followed by logistic regression.

    Scaling and reduction sit inside the pipeline, so each CV fold re-fits them
    on its own training part and nothing leaks from the validation part.
    """
    name, data = _load(dataset_name)
    n_total, k, method = data.data.shape[1], int(n_components), _key(method)
    if method not in ("pca", "sfs"):
        raise ValueError(f"method must be 'pca' or 'sfs', got '{method}'.")
    limit = n_total if method == "pca" else n_total - 1
    if not 1 <= k <= limit:
        raise ValueError(f"Shape mismatch: n_components={k} but dataset '{name}' has only "
                         f"{n_total} features. Use a value between 1 and {limit}.")
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction must be 'forward' or 'backward', got '{direction}'.")

    def build():
        lr = LogisticRegression(max_iter=1000, random_state=SEED)
        reducer = PCA(n_components=k, random_state=SEED) if method == "pca" else \
            SequentialFeatureSelector(lr, n_features_to_select=k, direction=direction,
                                      cv=3)
        return make_pipeline(StandardScaler(), reducer, lr)

    X_train, X_test, y_train, y_test = _split(data)
    pipe = build().fit(X_train, y_train)
    reducer = pipe[1]
    if method == "pca":
        ratio = reducer.explained_variance_ratio_
        detail = {"explained_variance_ratio": [round(float(v), 4) for v in ratio],
                  "total_explained_variance": round(float(ratio.sum()), 4)}
    else:
        detail = {"selected_features": [str(f) for f, keep in
                                        zip(data.feature_names, reducer.get_support()) if keep]}
    base = cross_val_score(make_sklearn_model("logistic_regression")[1],
                           data.data, data.target, cv=_cv())
    return json.dumps({
        "method": method, "dataset": name, "features_before": n_total, "features_after": k,
        **detail, **_cv_metrics(cross_val_score(build(), data.data, data.target, cv=_cv(),
                                                  n_jobs=5)),
        **_test_metrics(name, y_test, pipe.predict(X_test)),
        "all_features_cv_mean_accuracy": round(float(base.mean()), 4)})


# ------------------------------------------ Task 2.2 (3): regularised deep net
class DeepClassifier(nn.Module):
    """[Linear -> BatchNorm1d -> ReLU -> Dropout] x L, then a linear output layer."""

    def __init__(self, input_dim, hidden_dims, n_classes, dropout=0.3, batch_norm=True):
        super().__init__()
        layers, width = [], input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(width, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _check_loss(loss, epoch, lr):
    if not torch.isfinite(loss):
        raise NaNLossError(f"NaN loss at epoch {epoch + 1} with lr={lr}. Training diverged; "
                           "use a smaller learning rate such as 0.01 or 0.001.")


def _make_scheduler(kind, optimizer, epochs):
    if kind == "none":
        return None
    if kind == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.3)
    if kind == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if kind == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    raise ValueError(f"scheduler must be one of none, step, cosine, plateau; got '{kind}'.")


def predict_torch(model, scaler, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(scaler.transform(X), dtype=torch.float32)).argmax(1).numpy()


def fit_deep_classifier(X, y, hidden_dims=(64, 32), dropout=0.3, batch_norm=True, epochs=60,
                        lr=0.01, weight_decay=1e-4, scheduler="cosine", optimizer="adam",
                        batch_size=32, input_dim=None, seed=SEED):
    """Train on 80 % of (X, y), validate on 20 %, and keep the best-validation weights."""
    torch.manual_seed(seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_val = (torch.tensor(scaler.transform(a), dtype=torch.float32) for a in (X_tr, X_val))
    y_tr, y_val = (torch.tensor(a, dtype=torch.long) for a in (y_tr, y_val))
    model = DeepClassifier(input_dim or X.shape[1], hidden_dims, len(np.unique(y)),
                           dropout, batch_norm)
    if optimizer not in ("adam", "sgd"):
        raise ValueError(f"optimizer must be 'adam' or 'sgd', got '{optimizer}'.")
    opt = (optim.Adam if optimizer == "adam" else optim.SGD)(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    sched, criterion = _make_scheduler(scheduler, opt, epochs), nn.CrossEntropyLoss()
    best = {"val_loss": float("inf"), "val_acc": 0.0, "epoch": 0, "state": None}
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X_tr)).split(batch_size):
            if len(idx) < 2:  # BatchNorm1d cannot normalise a batch of one
                continue
            opt.zero_grad()
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            _check_loss(loss, epoch, lr)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            logits = model(X_val)
            val_loss = criterion(logits, y_val)
            val_acc = (logits.argmax(1) == y_val).float().mean().item()
        _check_loss(val_loss, epoch, lr)
        if val_loss.item() < best["val_loss"]:
            best = {"val_loss": val_loss.item(), "val_acc": val_acc, "epoch": epoch + 1,
                    "state": copy.deepcopy(model.state_dict())}
        if sched is not None:
            sched.step(val_loss.item()) if scheduler == "plateau" else sched.step()
    model.load_state_dict(best.pop("state"))
    best.update(train_loss=total / len(X_tr), final_lr=opt.param_groups[0]["lr"])
    return model, scaler, best


def train_deep_classifier(dataset_name: str, hidden_dims: list = None, dropout: float = 0.3,
                          batch_norm: bool = True, epochs: int = 60, lr: float = 0.01,
                          scheduler: str = "cosine", optimizer: str = "adam",
                          weight_decay: float = 1e-4, input_dim: int = None) -> str:
    """Deep PyTorch classifier with Dropout, BatchNorm1d and an LR scheduler."""
    name, data = _load(dataset_name)
    hidden = [64, 32] if hidden_dims is None else \
        [hidden_dims] if isinstance(hidden_dims, int) else [int(h) for h in hidden_dims]
    if not hidden or min(hidden) < 1:
        raise ValueError(f"hidden_dims must be a list of positive integers, got {hidden_dims}.")
    if not 0 <= float(dropout) < 1:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
    if not 1 <= int(epochs) <= 1000:
        raise ValueError(f"epochs must be between 1 and 1000, got {epochs}.")
    if float(lr) <= 0:
        raise ValueError(f"lr must be positive, got {lr}.")
    X_train, X_test, y_train, y_test = _split(data)
    model, scaler, info = fit_deep_classifier(
        X_train, y_train, hidden, float(dropout), bool(batch_norm), int(epochs), float(lr),
        float(weight_decay), _key(scheduler), _key(optimizer), input_dim=input_dim)
    return json.dumps({
        "framework": "PyTorch", "model": "deep_classifier", "dataset": name,
        "hidden_dims": hidden, "dropout": float(dropout), "batch_norm": bool(batch_norm),
        "scheduler": _key(scheduler), "lr": float(lr), "best_epoch": info["epoch"],
        "train_loss": round(info["train_loss"], 4), "val_loss": round(info["val_loss"], 4),
        "val_accuracy": round(info["val_acc"], 4),
        **_test_metrics(name, y_test, predict_torch(model, scaler, X_test))})


# ----------------------------------------------- Task 2.3: paired comparison
COMPARABLE = ["decision_tree", "logistic_regression", "random_forest", "svc", "mlp",
              "deep_classifier"]


def fit_predict(model, X_train, y_train, X_test, seed=SEED):
    """Fit one of COMPARABLE with default settings and predict X_test."""
    if model == "deep_classifier":
        net, scaler, _ = fit_deep_classifier(X_train, y_train, seed=seed)
        return predict_torch(net, scaler, X_test)
    if model == "mlp":
        net, scaler, _ = fit_simple_mlp(X_train, y_train, seed=seed)
        return predict_torch(net, scaler, X_test)
    clf = SEARCH_SPACES["svc"][0]() if model == "svc" else make_sklearn_model(model)[1]
    return clf.fit(X_train, y_train).predict(X_test)


def corrected_t_test(a, b, test_train_ratio):
    """Nadeau-Bengio corrected resampled t-test (two-sided) for paired CV scores."""
    diff = np.asarray(a) - np.asarray(b)
    variance = diff.var(ddof=1)
    if variance < 1e-15:
        return 0.0, 1.0
    t = diff.mean() / np.sqrt((1 / len(diff) + test_train_ratio) * variance)
    return float(t), float(2 * stats.t.sf(abs(t), len(diff) - 1))


def compare_models(dataset_name: str, models: list) -> str:
    """Compare models on the same 5 folds and test whether the winner's lead is real."""
    name, data = _load(dataset_name)
    alias = {"svm": "svc", "pytorch_mlp": "mlp"}
    names = [alias.get(_key(m), _key(m)) for m in ([models] if isinstance(models, str) else models)]
    bad = [m for m in names if m not in COMPARABLE]
    if bad or len(set(names)) < 2:
        raise ValueError(f"models must be a list of at least two of {COMPARABLE}, got {models}.")
    X, y = data.data, data.target
    scores, recalls = {}, {}
    for m in dict.fromkeys(names):
        pred, scores[m] = np.empty_like(y), []
        for train, test in _cv().split(X, y):
            pred[test] = fit_predict(m, X[train], y[train], X[test])
            scores[m].append(accuracy_score(y[test], pred[test]))
        # Recall of class 0 over all out-of-fold predictions (malignant in breast_cancer).
        recalls[m] = round(float((pred[y == 0] == 0).mean()), 4)
    ranked = sorted(scores, key=lambda m: -np.mean(scores[m]))
    best, second = ranked[:2]
    lead = float(np.mean(scores[best]) - np.mean(scores[second]))
    std = float(np.std(scores[best], ddof=1))
    _, p = corrected_t_test(scores[best], scores[second], 0.25)
    rows = {m: _cv_metrics(scores[m]) for m in ranked}
    out = {"dataset": name, "results": rows, "best_model": best, "second_model": second,
           "lead": round(lead, 4), "lead_larger_than_cv_std": lead > std, "p_value": round(p, 4),
           "lowest_variance_model": min(rows, key=lambda m: rows[m]["cv_std"]),
           "conclusion": f"{best} is best, but its lead over {second} is not statistically "
                         "significant" if p >= 0.05 else
                         f"{best} is significantly better than {second}"}
    if name == "breast_cancer":
        for m in ranked:
            rows[m]["malignant_recall"] = recalls[m]
        out["best_for_screening"] = max(ranked, key=lambda m: recalls[m])
    return json.dumps(out)


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "reduce_features": reduce_features,
    "train_deep_classifier": train_deep_classifier,
    "compare_models": compare_models,
}

if __name__ == "__main__":  # quick manual check of every tool
    warnings.simplefilter("error")
    for tool, kw in [("load_dataset_summary", {}), ("train_sklearn_model", {"model_type": "random_forest"}),
                     ("train_pytorch_mlp", {}), ("tune_hyperparameters", {}),
                     ("tune_hyperparameters", {"model_type": "decision_tree", "search_type": "random"}),
                     ("reduce_features", {"n_components": 5}),
                     ("reduce_features", {"method": "sfs", "n_components": 5}),
                     ("train_deep_classifier", {})]:
        print(tool, kw, "->", AVAILABLE_TOOLS[tool]("breast_cancer", **kw), "\n")
