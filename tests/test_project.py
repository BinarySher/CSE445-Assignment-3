"""Offline tests: the LLM is replaced by scripted replies, so Ollama is not needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "problem1")]

import benchmark_runner as br  # noqa: E402
import ml_tools as mt  # noqa: E402
import q_learning as ql  # noqa: E402
import react_agent as ra  # noqa: E402


# ---- Problem 1
def test_environment():
    assert ql.step((0, 0), "UP") == ((0, 1), 0.0, False)
    assert ql.step((0, 0), "LEFT") == ((0, 0), 0.0, False)
    assert ql.step((1, 0), "UP") == ((1, 1), 1.0, True)


def test_q_star_and_learning():
    star = ql.optimal_q()
    assert star[0] == pytest.approx([0.9, 0.81, 0.81, 0.9])
    q, _, steps, rewards = ql.train()
    assert len(steps) == 500 and set(rewards) == {1.0}
    assert q[0].max() == pytest.approx(0.9, abs=0.01)
    assert not q[3].any()
    for s, acts in ql.greedy_policy(q).items():
        assert set(acts) <= set(ql.greedy_policy(star)[s])


# ---- parser
def test_parse_nested_json_and_drops_invented_text():
    text = ('Thought: x\nAction: train_deep_classifier\nAction Input: {"dataset_name": "wine", '
            '"hidden_dims": [8, 4], "x": {"a": 1}}\nResult: 0.99\nFinal Answer: 0.99')
    r = ra.parse_reply(text)
    assert r["kind"] == "action" and r["args"]["x"] == {"a": 1}
    assert "Final Answer" not in r["text"]


def test_parse_action_after_premature_answer_and_call_syntax():
    r = ra.parse_reply('Final Answer: RF is best.\nAction: compare_models(dataset_name="wine", '
                       'models=["svc", "mlp"])')
    assert r["kind"] == "action" and r["args"]["models"] == ["svc", "mlp"]
    assert "RF is best" not in r["text"]


def test_coerce_arguments():
    args = {"dataset_name": "wine", "hidden_dims": "[8, 4]", "lr": "0.01"}
    fixed = ra.coerce_arguments(mt.train_deep_classifier, args)
    assert fixed == {"dataset_name": "wine", "hidden_dims": [8, 4], "lr": 0.01}


@pytest.mark.parametrize("blob", ['{"a": 1,}', "{'a': 1}", '{"a": 1}'])
def test_parse_lenient_json(blob):
    assert ra.parse_reply(f"Action: t\nAction Input: {blob}")["args"] == {"a": 1}


@pytest.mark.parametrize("text", ["hello", "Action: t", "Action: t\nAction Input: {bad json}",
                                  'Action: t\nAction Input: {"a": 1'])
def test_parse_invalid(text):
    assert ra.parse_reply(text)["kind"] == "invalid"


# ---- error handling
@pytest.mark.parametrize("tool,args,kind", [
    ("nope", {}, "UNKNOWN_TOOL"),
    ("train_sklearn_model", {"dataset_name": "wine", "model_type": "xgb"}, "INVALID_PARAMETER"),
    ("train_sklearn_model", {"dataset_name": "wine", "depth": 3}, "INVALID_PARAMETER"),
    ("reduce_features", {"dataset_name": "wine", "n_components": 20}, "SHAPE_MISMATCH"),
    ("train_deep_classifier", {"dataset_name": "wine", "input_dim": 10}, "SHAPE_MISMATCH"),
    ("train_deep_classifier", {"dataset_name": "wine", "lr": 1e6, "optimizer": "sgd"}, "NAN_LOSS"),
])
def test_error_classes(tool, args, kind):
    out = ra.execute_tool(tool, args)
    assert not out["ok"] and out["error_type"] == kind


def test_ungrounded_scores():
    obs = ['{"acc": 0.9561}']
    assert ra.ungrounded_scores("0.9561 or 95.61% or 0.96", obs) == []
    assert ra.ungrounded_scores("0.9912", obs) == ["0.9912"]


def test_models_not_run():
    obs = ['{"model": "decision_tree"}', '{"model": "mlp"}']
    assert ra.models_not_run("train a Random Forest and a PyTorch MLP", obs) == ["random_forest"]


@pytest.mark.parametrize("text,ok", [
    ("leads by a statistically significant margin (p_value = 0.7922).", False),
    ("the lead is not statistically significant (p_value = 0.7922).", True),
    ("LR is significantly better, with a p-value of 0.0399.", True),
    ("the difference is not significant (p = x, p_value: 0.0399)", False),
    ("a significant amount of data", True)])
def test_wrong_significance(text, ok):
    assert (ra.wrong_significance(text) == []) is ok


def test_tools_not_reported():
    calls = [{"ok": True, "tool": "reduce_features", "observation": '{"test_accuracy": 0.9722}'}]
    assert ra.tools_not_reported("run reduce_features", calls, "it was bad") == ["reduce_features"]
    assert ra.tools_not_reported("run reduce_features", calls, "97.22 %") == []


# ---- controller with a scripted model
def scripted(monkeypatch, replies):
    it = iter(replies)
    monkeypatch.setattr(ra, "query_local_llm", lambda prompt, **kw: {"response": next(it)})


def test_loop_recovers_and_rejects_invented_scores(monkeypatch):
    scripted(monkeypatch, [
        "Final Answer: 0.99",
        'Action: reduce_features\nAction Input: {"dataset_name": "wine", "n_components": 20}',
        'Action: reduce_features\nAction Input: {"dataset_name": "wine", "n_components": 5}',
        "Final Answer: accuracy 0.1234",
        "Final Answer: done"])
    r = ra.run_agent_loop("x", verbose=False)
    assert (r["status"], r["errors_recovered"], r["answers_rejected"]) == ("completed", 1, 2)


def test_loop_rejects_answer_that_skips_a_named_tool(monkeypatch):
    load = 'Action: load_dataset_summary\nAction Input: {"dataset_name": "%s"}'
    pca = 'Action: reduce_features\nAction Input: {"dataset_name": "wine"}'
    score = json.loads(mt.reduce_features("wine"))["cv_mean_accuracy"]
    scripted(monkeypatch, [load % "wine", "Final Answer: done", pca,
                           f"Final Answer: PCA reached {score}"])
    r = ra.run_agent_loop("load it, then use reduce_features", verbose=False)
    assert (r["status"], r["answers_rejected"], r["tool_calls"]) == ("completed", 1, 2)


def test_loop_asks_for_the_answer_when_nothing_is_left(monkeypatch):
    load = 'Action: load_dataset_summary\nAction Input: {"dataset_name": "wine"}'
    scripted(monkeypatch, [load] * 3 + ["The wine dataset has 178 samples."])
    r = ra.run_agent_loop("How large is wine?", verbose=False)
    assert r["status"] == "completed" and r["answer"].startswith("The wine dataset")


def test_loop_stops_at_limit(monkeypatch):
    scripted(monkeypatch, ["nonsense"] * 3)
    assert ra.run_agent_loop("x", 3, verbose=False)["status"] == "max_iterations_reached"


def test_benchmark_check():
    calls = [{"ok": True, "tool": "train_sklearn_model", "observation": json.dumps(
        {"dataset": d, "model": m, "cv_mean_accuracy": .9, "cv_std": .01, "test_accuracy": .95})}
        for d in br.BENCH_DATASETS for m in br.MODELS]
    rows = [f"| {d} | {m} | 0.9 | 0.01 | 0.95 |" for d in br.BENCH_DATASETS for m in br.MODELS]
    calls += [{"ok": True, "tool": "compare_models", "observation": json.dumps(
        {"dataset": d, "best_model": "random_forest", "lead": .02, "p_value": p,
         "lowest_variance_model": "decision_tree"})} for d, p in (("wine", .3), ("breast_cancer", .01))]
    second = ["| Wine | Random Forest | 0.02 | 0.3 | no | Decision Tree |",
              "| breast_cancer | random_forest | 0.02 | 0.01 | yes | decision_tree |"]
    assert "missing" in br.check_benchmark(calls[:5], "")
    assert "wrong rows" in br.check_benchmark(calls, "\n".join(rows[:5]))
    assert "second table" in br.check_benchmark(calls, "\n".join(rows + second[:1]))
    false_claim = second[0].replace("no", "yes")
    assert "row for wine" in br.check_benchmark(calls, "\n".join(rows + [false_claim, second[1]]))
    assert br.check_benchmark(calls, "\n".join(rows + second)) is None


# ---- tools
@pytest.mark.parametrize("tool,args", [
    ("load_dataset_summary", {}),
    ("train_sklearn_model", {"model_type": "Random Forest"}),
    ("train_pytorch_mlp", {}),
    ("tune_hyperparameters", {"model_type": "svc", "search_type": "random"}),
    ("tune_hyperparameters", {"model_type": "decision_tree"}),
    ("reduce_features", {"method": "pca", "n_components": 3}),
    ("reduce_features", {"method": "sfs", "n_components": 3}),
    ("compare_models", {"models": ["svc", "mlp", "deep_classifier"]}),
    ("train_deep_classifier", {"scheduler": "plateau"}),
    ("train_deep_classifier", {"scheduler": "step", "hidden_dims": [16]}),
])
def test_tools_run_and_repeat(tool, args):
    first = json.loads(mt.AVAILABLE_TOOLS[tool]("wine", **args))
    assert first == json.loads(mt.AVAILABLE_TOOLS[tool]("wine", **args))
    if "test_accuracy" in first:
        assert first["test_accuracy"] > 0.8


def test_statistics():
    a, b = np.array([.9, .92, .91, .93]), np.array([.8, .81, .83, .8])
    assert mt.corrected_t_test(a, b, .25)[1] < 0.05
    assert mt.corrected_t_test(a, a, .25)[1] == 1.0
    assert br.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
