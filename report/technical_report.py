"""Builds Technical_Report.pdf. All tables are read from results/*.json."""
import json

from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak

from pdf_common import ROOT, build, bullets, equation, figure, h, header, p, table

NAMES = {"decision_tree": "Decision tree", "random_forest": "Random forest", "svc": "SVM (RBF)",
         "deep_classifier": "Deep net", "logistic_regression": "Logistic regression"}
TRACES = [("single_tool", "1 Dataset question"), ("multi_tool", "2 Clinical comparison"),
          ("advanced_tools", "3 Tuning, PCA, deep net"), ("heal_shape", "4 Shape errors (injected)"),
          ("heal_nan", "5 NaN loss (injected)"), ("benchmark", "6 Benchmark 3 × 2")]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def pm(x, digits=2):
    return f"{x['mean']:.{digits}f} ± {x['std']:.{digits}f}"


def story(name, sid):
    gpu, cpu, st = load("latency_gpu.json"), load("latency_cpu.json"), load("statistics.json")["datasets"]
    text = json.loads((ROOT / "report" / "findings.json").read_text(encoding="utf-8"))
    s = header("An Autonomous ML Agent on a Local LLM",
               "CSE 445 Machine Learning, Assignment 3, Problem 2: technical report", name, sid)
    url = "https://github.com/BinarySher/CSE445-Assignment-3"
    s.insert(-1, p(f'<b>GitHub repository:</b> <a href="{url}" color="#1f4e9c">{url}</a>'))
    s += [p(text["summary"])]

    s += [h("1. System and controller loop"),
          p("Everything runs in Ubuntu 22.04 on WSL2. The laptop has an Intel i7-11800H and an RTX 3050 Ti with 4 GB, and WSL gets 8 GB "
            f"of memory. Ollama {gpu['ollama']} serves llama3.2:3b (3.2 billion parameters, 4-bit Q4_K_M) with an 8192-token "
            "context. The controller follows the ReAct pattern [1]. The model writes a thought and one action, the controller runs "
            "that tool, and the result goes back to the model as an observation."),
          figure("architecture.png", "Figure 1. The ReAct controller loop. Blue boxes are the controller (react_agent.py).", 0.86),
          p("The reference loop trusts whatever the model writes, and with a 3B model that went wrong even in runs that looked finished. "
            "In early runs the model invented four of six benchmark rows, trained a decision tree but reported a random forest, and called "
            "p = 0.79 significant. I added three layers to the controller to deal with this:")]
    s += bullets([
        "<b>Tolerant parsing.</b> The parser accepts nested JSON, Python-style literals and quoted lists. If a reply contains several "
        "actions, only the first one runs, and any text the model invented after it is dropped.",
        "<b>Self-healing.</b> Exceptions are sorted into types (SHAPE_MISMATCH, NAN_LOSS, INVALID_PARAMETER, UNKNOWN_TOOL) and sent "
        "back with a hint. Repeated calls are blocked, and the temperature goes up while the model is stuck.",
        "<b>Answer checks.</b> The controller rejects a Final Answer if requested work is missing, if a quoted score never appeared in an "
        "observation, or if the wording about significance contradicts the p-value. For the benchmark it also checks every row of both "
        "result tables. A rejection says what is missing or repeats the agent's own observations, but it never supplies new results."])

    s += [CondPageBreak(6 * cm), h("2. LLM latency in WSL2"),
          table([["Prompt (tokens)", "Device", "First token (s)", "Prompt (tokens/s)", "Output (tokens/s)"]] +
                [[f"{r['sizes'][z]['prompt_tokens']['mean']:.0f}", d, pm(r["sizes"][z]["ttft_s"]),
                  pm(r["sizes"][z]["prompt_tps"], 0), pm(r["sizes"][z]["output_tps"], 1)]
                 for z in ("short", "medium", "long") for r, d in ((gpu, "GPU + CPU"), (cpu, "CPU only"))],
                [0.18, 0.18, 0.2, 0.22, 0.22],
                f"Table 1. Mean ± SD over {gpu['repeats']} (GPU) and {cpu['repeats']} (CPU) runs, 64 output tokens, prompt cache defeated."),
          figure("latency.png", "Figure 2. Latency by prompt length.", 0.86),
          p(text["latency"])]

    s += [h("3. Mathematical comparison of the models"),
          p("The course textbook [3] covers all of these model types."),
          table([["Model", "What it minimizes or computes", "Consequence for bias and variance"],
                 ["Decision tree", "Greedy splits that reduce Gini impurity 1 − Σ<sub>k</sub> p<sub>k</sub>² (depth ≤ 4)",
                  "Splits follow the axes. A small change in the data can change the top split, so variance is high."],
                 ["Random forest", "Average of B = 50 trees on bootstrap samples with random feature subsets",
                  "Averaging lowers variance (equation 1), while bias stays close to that of one tree."],
                 ["Logistic regression", "Cross-entropy + L2 penalty; convex, one global optimum",
                  "Linear boundary: low variance, but biased if classes are not linearly separable."],
                 ["SVM (RBF)", "½‖w‖² + C Σ ξ<sub>i</sub> with kernel exp(−γ‖x − x′‖²)",
                  "Maximum margin. C and γ trade bias against variance."],
                 ["Deep net (64, 32)", "Cross-entropy by Adam; non-convex. 4,322 trainable weights on breast cancer",
                  "Low bias. Dropout, BatchNorm, weight decay and best-epoch selection limit the variance."]],
                [0.18, 0.42, 0.40]),
          p("For B trees with prediction variance σ² and pairwise correlation ρ, the variance of the forest average is"),
          equation(r"\mathrm{Var}\left(\bar f\right)=\rho\,\sigma^2+\frac{1-\rho}{B}\,\sigma^2\qquad(1)", 9.5),
          p("Adding trees therefore shrinks only the second term, and it is the random feature subsets that reduce ρ. The folds of a "
            "cross-validation share training data, so an ordinary paired t-test is too optimistic. I use the corrected statistic of "
            "Nadeau and Bengio [2] for all comparisons, computed on the n paired fold differences with mean d̄ and variance s²:"),
          equation(r"t=\frac{\bar d}{\sqrt{\left(\frac{1}{n}+\frac{n_{test}}{n_{train}}\right)s^2}},\qquad df=n-1\qquad(2)", 9.5)]

    s += [h("4. Statistical results"),
          p("The numbers in Table 2 come from a separate run without the LLM. It used 10 repeats of 5-fold cross-validation (n = 50), with "
            "the same splits for every model and scaling fitted inside each training fold. The p-values are Holm-adjusted for the 10 "
            "model pairs per dataset.")]
    rows = [["Model", "Wine: mean ± SD", "p vs. logistic", "Breast cancer: mean ± SD", "p vs. logistic"]]
    for m in ("logistic_regression", "svc", "deep_classifier", "random_forest", "decision_tree"):
        row = [NAMES[m]]
        for ds in ("wine", "breast_cancer"):
            x = st[ds]["models"][m]
            pv = next((f"{t['p_holm']:.3f}" for t in st[ds]["tests"] if {t["a"], t["b"]} == {m, "logistic_regression"}), "–")
            row += [f"{x['mean']:.4f} ± {x['std']:.4f}", pv]
        rows.append(row)
    s += [table(rows, [0.22, 0.22, 0.15, 0.26, 0.15], "Table 2. Accuracy over 50 paired folds."),
          figure("model_comparison.png", "Figure 3. Mean accuracy ± 1 SD over 50 folds. Some bars pass 1.0 because they are symmetric, although accuracy cannot.", 0.9),
          p(text["statistics"]), p(text["tools"])]

    s += [h("5. Agent behaviour")]
    rows = [["Request", "Status", "Steps", "Tool calls", "Errors / recovered", "Answers rejected", "Time (s)", "Other seeds completed"]]
    for key, label in TRACES:
        r, rel = load(f"trace_{key}.json"), load(f"reliability_{key}.json")
        rows.append([label, r["status"].replace("_", " "), r["steps"], r["tool_calls"],
                     f"{r['tool_errors']} / {r['errors_recovered']}", r["answers_rejected"], f"{r['wall_seconds']:.0f}",
                     f"{sum(x['status'] == 'completed' for x in rel)} of {len(rel)}"])
    s += [table(rows, [0.23, 0.13, 0.08, 0.09, 0.13, 0.12, 0.09, 0.13],
                "Table 3. The six logged runs (seed 42) and three repeats of each with other seeds.")]
    s += [p(t) for t in text["agent"]]
    s += [h("6. Limitations")] + bullets(text["limitations"])
    s += [h("References"),
          p("[1] S. Yao et al., “ReAct: Synergizing reasoning and acting in language models,” <i>ICLR</i>, 2023."),
          p("[2] C. Nadeau and Y. Bengio, “Inference for the generalization error,” <i>Machine Learning</i>, vol. 52, pp. 239–281, 2003."),
          p("[3] S. Raschka, Y. Liu and V. Mirjalili, <i>Machine Learning with PyTorch and Scikit-Learn</i>. Packt, 2022."),
          p("[4] Anthropic, <i>Claude Code</i>, AI coding assistant, 2026. Used for the code and the first draft of this report.")]
    return s


def main(name="", sid=""):
    build(ROOT / "Technical_Report.pdf", story(name, sid), "CSE 445 Assignment 3, Problem 2: Technical Report")
