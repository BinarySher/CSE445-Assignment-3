"""Agent traces, the 3 x 2 benchmark, and the statistical comparison (Task 2.3).

    python benchmark_runner.py --list
    python benchmark_runner.py --trace benchmark     # one agent trace -> logs/
    python benchmark_runner.py --trace all
    python benchmark_runner.py --reliability all     # 3 more seeds of each trace
    python benchmark_runner.py --stats               # no LLM: repeated CV + tests
"""
import argparse
import json
import re
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from ml_tools import DATASETS, SEED, corrected_t_test, fit_predict
from react_agent import run_agent_loop

ROOT = Path(__file__).parent
MODELS = ["decision_tree", "logistic_regression", "random_forest"]
BENCH_DATASETS = ["wine", "breast_cancer"]

BENCHMARK_PROMPT = """Run a cross-validation benchmark of 3 algorithms on 2 datasets.
Algorithms: decision_tree, logistic_regression, random_forest. Datasets: wine, breast_cancer.
Call train_sklearn_model once for each of the 6 algorithm and dataset combinations, one call per reply.
Then call compare_models with all 3 algorithms, once for wine and once for breast_cancer.
After all 8 observations, write the Final Answer with:
1. A Markdown table with 6 rows and exactly these columns:
| Dataset | Model | CV Mean Accuracy | CV Std | Test Accuracy |
2. A second Markdown table with 2 rows, copied from the compare_models Observations, with exactly these columns:
| Dataset | Best Model | Lead | p_value | Significant (yes/no) | Lowest Variance Model |
A lead is significant only if p_value is below 0.05.
3. A short recommendation based on both tables."""

TRACES = {
    "single_tool": ("01_single_tool.log",
                    "How many samples, features and classes does the wine dataset have? "
                    "Are there missing values?"),
    "multi_tool": ("02_multi_tool_clinical.log",
                   "Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
                   "compare their accuracies, and recommend the best model for clinical screening."),
    "advanced_tools": ("03_advanced_tools.log",
                       "On the breast_cancer dataset: run tune_hyperparameters for an SVC with grid "
                       "search, then reduce_features to 5 components with PCA, then "
                       "train_deep_classifier with hidden_dims [64, 32], dropout 0.3 and the cosine scheduler. Compare the three "
                       "approaches."),
    # The next two requests contain faulty settings on purpose (fault injection).
    "heal_shape": ("04_self_healing_shape.log",
                   "On the wine dataset, first run reduce_features with method pca and "
                   "n_components 20. Then run train_deep_classifier with hidden_dims [32, 16] and "
                   "input_dim 10. Report the scores of both."),
    "heal_nan": ("05_self_healing_nan.log",
                 "Train the deep classifier on the wine dataset with the sgd optimizer and "
                 "lr 1000000. Report the validation and test accuracy."),
    "benchmark": ("06_benchmark_3x2.log", BENCHMARK_PROMPT),
}


# -------------------------------------------------------------- agent benchmark
def benchmark_results(calls):
    """{(dataset, model): scores} from the successful tool calls."""
    rows = [json.loads(c["observation"]) for c in calls
            if c["ok"] and c["tool"] == "train_sklearn_model"]
    return {(r["dataset"], r["model"]): r for r in rows}


def check_benchmark(calls, answer):
    """Tell the agent what is missing or wrong; None when the answer is complete.

    It never supplies a result: every number it repeats comes from the agent's own calls.
    """
    done = benchmark_results(calls)
    missing = [(d, m) for d in BENCH_DATASETS for m in MODELS if (d, m) not in done]
    if missing:
        d, m = missing[0]
        return (f"{len(missing)} experiments are still missing: {missing}. Do not write "
                "a Final Answer yet. Next call "
                f'train_sklearn_model with {{"dataset_name": "{d}", "model_type": "{m}"}}.')
    compared = {json.loads(c["observation"])["dataset"] for c in calls
                if c["ok"] and c["tool"] == "compare_models"}
    if todo := [d for d in BENCH_DATASETS if d not in compared]:
        return (f"The comparison for {todo[0]} is still missing. Do not write a Final Answer yet. "
                f'Next call compare_models with {{"dataset_name": "{todo[0]}", '
                f'"models": {json.dumps(MODELS)}}}.')
    if not answer:
        return ("All 8 experiments are finished. Do not call a tool. Write the Final Answer with "
                "the 6-row table (point 1), the 2-row table (point 2) and the recommendation (point 3).")
    rows = [re.sub(r"[ \-]", "_", line.lower()) for line in answer.splitlines()
            if line.strip().startswith("|")]
    wrong = []
    for (d, m), r in done.items():
        if d not in BENCH_DATASETS:
            continue
        wanted = [r["cv_mean_accuracy"], r["cv_std"], r["test_accuracy"]]
        # Any row may match: a row can also mention other models, e.g. in a "best" column.
        candidates = [[float(n) for n in re.findall(r"\d*\.\d+|\d+", x)]
                      for x in rows if d in x and m in x]
        if not any(all(any(abs(w - n) < 1e-9 for n in row) for w in wanted) for row in candidates):
            wrong.append(f"{d}, {m}: cv_mean_accuracy {wanted[0]}, cv_std {wanted[1]}, "
                         f"test_accuracy {wanted[2]}")
    if wrong:
        return ("The Markdown table has missing or wrong rows. The Observations say:\n"
                + "\n".join(wrong) + "\nDo not call a tool. Write the complete Final Answer again "
                "with all three points.")
    for r in (json.loads(c["observation"]) for c in calls
              if c["ok"] and c["tool"] == "compare_models"):
        wanted = [r["dataset"], r["best_model"], str(r["lead"]), str(r["p_value"]),
                  "yes" if r["p_value"] < 0.05 else "no", r["lowest_variance_model"]]
        if not any([cell.strip("_* `") for cell in x.strip("|").split("|")] == wanted for x in rows):
            return (f"The first table is correct. In the second table the row for {r['dataset']} is "
                    f"missing or wrong. Its Observation says: best_model {wanted[1]}, lead {wanted[2]}, "
                    f"p_value {wanted[3]}, lowest_variance_model {wanted[5]}. Do not call a tool. "
                    "Write the complete Final Answer again with all three points.")
    return None


def run_trace(name):
    log, task = TRACES[name]
    result = run_agent_loop(task, max_iterations=24 if name == "benchmark" else 12,
                            final_check=check_benchmark if name == "benchmark" else None,
                            log_path=ROOT / "logs" / log)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"trace_{name}.json").write_text(json.dumps(result, indent=2),
                                                         encoding="utf-8")
    if name == "benchmark" and result["answer"]:
        (ROOT / "results" / "agent_benchmark_answer.md").write_text(
            f"<!-- Final Answer of the agent, unedited. Status: {result['status']} -->\n\n"
            + result["answer"] + "\n", encoding="utf-8")
    return result


def run_reliability(name, seeds=(1, 2, 3)):
    """Repeat one trace with other sampling seeds. One good run could be luck."""
    log, task = TRACES[name]
    rows = []
    for seed in seeds:
        r = run_agent_loop(task, max_iterations=24 if name == "benchmark" else 12, verbose=False,
                           final_check=check_benchmark if name == "benchmark" else None,
                           log_path=ROOT / "logs" / "reliability" / f"{log[:-4]}_seed{seed}.log",
                           options={"seed": seed})
        rows.append({"seed": seed, **{k: v for k, v in r.items() if k not in ("calls", "llm")}})
        print(f"{name:<15} seed={seed} {r['status']:<24} steps={r['steps']:<3} "
              f"errors={r['tool_errors']} recovered={r['errors_recovered']} "
              f"rejected={r['answers_rejected']} {r['wall_seconds']} s", flush=True)
    (ROOT / "results" / f"reliability_{name}.json").write_text(json.dumps(rows, indent=2),
                                                               encoding="utf-8")


# --------------------------------------------------------- statistical analysis
def _fold_score(dataset, model, train, test, seed):
    data = DATASETS[dataset]()
    pred = fit_predict(model, data.data[train], data.target[train], data.data[test], seed)
    return float((pred == data.target[test]).mean())


def holm(p_values):
    """Holm-adjusted p-values."""
    order, adjusted, running = np.argsort(p_values), np.empty(len(p_values)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def run_stats(repeats=10, folds=5):
    """Every model sees the same repeats x folds splits, so the scores are paired."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import RepeatedStratifiedKFold
    names = MODELS + ["svc", "deep_classifier"]
    report, started = {}, time.time()
    for ds in BENCH_DATASETS:
        data = DATASETS[ds]()
        cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED)
        splits = list(cv.split(data.data, data.target))
        flat = Parallel(n_jobs=4)(delayed(_fold_score)(ds, m, tr, te, SEED + i)
                                  for m in names for i, (tr, te) in enumerate(splits))
        scores = np.array(flat).reshape(len(names), len(splits))
        tests = []
        for i, j in combinations(range(len(names)), 2):
            t, p = corrected_t_test(scores[i], scores[j], 1 / (folds - 1))
            tests.append({"a": names[i], "b": names[j],
                          "mean_diff": float((scores[i] - scores[j]).mean()), "t": t, "p": p})
        for test, p in zip(tests, holm([x["p"] for x in tests])):
            test["p_holm"] = p
        report[ds] = {"models": {m: {"mean": float(s.mean()), "std": float(s.std(ddof=1)),
                                     "scores": s.tolist()} for m, s in zip(names, scores)},
                      "tests": tests}
        print(f"\n{ds}: {repeats} x {folds}-fold CV")
        for m, s in zip(names, scores):
            print(f"  {m:<20} {s.mean():.4f} +/- {s.std(ddof=1):.4f}")
        for x in tests:
            print(f"  {x['a']} - {x['b']}: diff={x['mean_diff']:+.4f} t={x['t']:+.2f} "
                  f"p={x['p']:.4f} p_holm={x['p_holm']:.4f}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "statistics.json").write_text(
        json.dumps({"repeats": repeats, "folds": folds, "datasets": report}), encoding="utf-8")
    print(f"\nDone in {time.time() - started:.0f} s -> results/statistics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", choices=[*TRACES, "all"])
    ap.add_argument("--reliability", choices=[*TRACES, "all"], help="3 more seeds per trace")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--list", action="store_true")
    opts = ap.parse_args()
    if opts.trace:
        for trace in TRACES if opts.trace == "all" else [opts.trace]:
            run_trace(trace)
    if opts.reliability:
        for trace in TRACES if opts.reliability == "all" else [opts.reliability]:
            run_reliability(trace)
    if opts.stats:
        run_stats()
    if opts.list or not (opts.trace or opts.stats or opts.reliability):
        for key, (file, text) in TRACES.items():
            print(f"{key:<15} logs/{file}\n    {text.splitlines()[0]}")
