"""Local ReAct agent controller (CSE 445, Assignment 3, Problem 2).

Loop:  Thought -> Action -> Action Input -> Observation -> ... -> Final Answer

Additions to the reference controller (Task 2.3):
  * parses nested JSON, Python-style literals and trailing commas
  * executes only the first action of a reply and drops anything invented after it
  * checks argument names against the tool signature before calling it
  * classifies failures (shape mismatch, NaN loss, invalid parameter, ...) and
    returns a hint, so that the model can reason about the error and retry
  * converts quoted lists and numbers to the type that the tool expects
  * blocks repeats of a call, keeps them out of the prompt and raises the
    temperature while the model is stuck; if no work is left, asks for the answer
  * rejects a Final Answer that has no tool results behind it, that skips a tool
    or model the user named, that quotes scores found in no observation, or that
    calls a result significant against its own p-value

Usage:
    python react_agent.py                       # default clinical-screening task
    python react_agent.py "your request" --log logs/my_run.log
"""
import argparse
import ast
import inspect
import json
import os
import re
import time
from pathlib import Path

import requests

from ml_tools import AVAILABLE_TOOLS, NaNLossError

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step-by-step and invoking external tools.
Datasets: iris, wine, breast_cancer.
You have access to the following tools:
1. load_dataset_summary(dataset_name: str) -> JSON summary of the dataset.
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> JSON test and 5-fold CV scores. model_type: decision_tree, logistic_regression, random_forest.
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01) -> JSON metrics of a simple PyTorch MLP.
4. tune_hyperparameters(dataset_name: str, model_type: str, search_type: str = "grid", cv: int = 5) -> JSON best parameters. model_type: svc, decision_tree. search_type: grid, random.
5. reduce_features(dataset_name: str, method: str = "pca", n_components: int = 2) -> JSON scores after feature reduction. method: pca, sfs.
6. train_deep_classifier(dataset_name: str, hidden_dims: list = [64, 32], dropout: float = 0.3, epochs: int = 60, lr: float = 0.01, scheduler: str = "cosine", optimizer: str = "adam", input_dim: int = None) -> JSON metrics of a deep PyTorch net with Dropout and BatchNorm. scheduler: none, step, cosine, plateau. Leave input_dim out: it is detected automatically.
7. compare_models(dataset_name: str, models: list) -> JSON paired 5-fold CV comparison with best model, lead and p-value. models: two or more of decision_tree, logistic_regression, random_forest, svc, mlp, deep_classifier.

To use a tool, you MUST strictly use this format:
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {"param_name": "value"}

Call exactly ONE tool per reply, then stop and wait for its Observation.
If an Observation reports an error, explain the cause in your next Thought and retry with corrected arguments.
Do only what the user asked. As soon as the Observations answer every part of the request, write the Final Answer.
Never invent results. Only quote numbers that appear in an Observation.

How to interpret results:
- cv_mean_accuracy with cv_std is more reliable than a single test_accuracy. If p_value is 0.05 or more, say that the difference is not statistically significant.
- For clinical screening a missed cancer is the worst error, so prefer the model with the higher malignant_recall and say so.

When you have gathered all necessary observations, format your output as:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response.
Begin!
"""


# --------------------------------------------------------------------- the LLM
def query_local_llm(prompt: str, **options) -> dict:
    """One completion from Ollama. Returns the full reply, including its timings."""
    payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.1, "seed": 42, "num_ctx": 8192,
                           "num_predict": 1024, "stop": ["Observation:"], **options}}
    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.text}")
    return response.json()


# --------------------------------------------------------------------- parsing
def _balanced_braces(text: str):
    """The first {...} block of text with nested braces kept, or None."""
    start = text.find("{")
    depth, quote, escaped = 0, None, False
    for i in range(start, len(text)) if start >= 0 else ():
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _loads(blob: str) -> dict:
    """JSON first, then JSON without trailing commas, then a Python literal."""
    for attempt in (json.loads, lambda b: json.loads(re.sub(r",\s*([}\]])", r"\1", b)),
                    ast.literal_eval):
        try:
            value = attempt(blob)
            if isinstance(value, dict):
                return value
        except (ValueError, SyntaxError):
            continue
    raise ValueError("Action Input is not valid JSON")


def _call_arguments(text: str):
    """Arguments of the variant  Action: tool(name="value"), or None."""
    try:
        call = ast.parse(text.strip().strip("`"), mode="eval").body
        return {k.arg: ast.literal_eval(k.value) for k in call.keywords} or None
    except (ValueError, SyntaxError, AttributeError):
        return None


def parse_reply(text: str) -> dict:
    """Split a reply into its parts.

    Returns {"kind": "action" | "final" | "invalid", "text": the part to keep, ...}.
    If a reply holds both an Action and a Final Answer, the action is executed:
    the answer was written without seeing the observation.
    """
    action = re.search(r"^\W*Action:\s*[`*\"]*([A-Za-z0-9_]+)(.*)$", text, re.MULTILINE)
    final = re.search(r"Final Answer:\**", text)
    if final and not action:
        return {"kind": "final", "text": text, "answer": text[final.end():].strip()}
    if not action:
        return {"kind": "invalid", "text": text,
                "error": "No Action found. Respond with Action/Action Input or Final Answer."}
    # Keep the thought, but not an answer that came before the action.
    start = final.start() if final and final.start() < action.start() else action.start()
    tool, before = action.group(1), text[:start].rstrip()
    before = before + "\n" if before else ""
    marker = re.search(r"Action Input:", text[action.end():])
    blob = _balanced_braces(text[action.end() + marker.end():]) if marker else None
    if blob is None:
        args = _call_arguments(tool + action.group(2))
        if args is None:
            return {"kind": "invalid", "text": before + action.group(0).strip(),
                    "error": 'Action Input is missing or incomplete. Write one JSON object, '
                             'e.g. {"dataset_name": "iris"}.'}
        blob = json.dumps(args)
    kept = f"{before}Action: {tool}\nAction Input: {blob}"
    try:
        return {"kind": "action", "text": kept, "tool": tool, "args": _loads(blob)}
    except ValueError:
        return {"kind": "invalid", "text": kept,
                "error": "Error parsing Action Input as JSON. Use double quotes and no comments."}


# ------------------------------------------------------ execution and recovery
def classify_error(exc: Exception) -> tuple:
    """Map an exception to (type, hint)."""
    msg = str(exc).lower()
    if isinstance(exc, NaNLossError) or "nan" in msg.split():
        return "NAN_LOSS", "The learning rate is too high. Retry with a much smaller lr, e.g. 0.01."
    if "shape" in msg or "size mismatch" in msg:
        return "SHAPE_MISMATCH", ("A size argument does not fit the dataset. Remove input_dim if "
                                  "you set it, or lower n_components to the allowed range.")
    if isinstance(exc, (ValueError, TypeError)):
        return "INVALID_PARAMETER", "Correct the argument named in the message and retry."
    return "TOOL_ERROR", "Simplify the arguments and retry."


def coerce_arguments(tool, args: dict) -> dict:
    """Small models often quote lists and numbers ("[32, 16]", "0.01"). Unquote a
    string when the tool expects something other than a string."""
    params, fixed = inspect.signature(tool).parameters, dict(args)
    for key, value in args.items():
        if isinstance(value, str) and key in params and params[key].annotation is not str:
            try:
                fixed[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass  # leave it: the tool reports a readable error
    return fixed


def execute_tool(name: str, args: dict) -> dict:
    """Run a tool. Returns {"ok": bool, "observation": str, "error_type": str | None}."""
    if name not in AVAILABLE_TOOLS:
        return {"ok": False, "error_type": "UNKNOWN_TOOL", "observation":
                f"ERROR [UNKNOWN_TOOL] Tool '{name}' not recognized. Tools: {list(AVAILABLE_TOOLS)}"}
    tool = AVAILABLE_TOOLS[name]
    try:
        params = inspect.signature(tool).parameters
        unknown = [k for k in args if k not in params]
        if unknown:
            raise TypeError(f"Unknown argument(s) {unknown}. Valid arguments: {list(params)}")
        return {"ok": True, "error_type": None, "observation": tool(**coerce_arguments(tool, args))}
    except Exception as exc:  # any tool failure becomes feedback for the model
        kind, hint = classify_error(exc)
        return {"ok": False, "error_type": kind,
                "observation": f"ERROR [{kind}] {exc} HINT: {hint}"}


def ungrounded_scores(answer: str, observations: list) -> list:
    """Decimals such as 0.9561 or 95.61% in the answer that match no observed number."""
    seen = [float(x) for o in observations for x in re.findall(r"\d+\.\d+", o)]
    bad = []
    for number, percent in re.findall(r"(?<![\d.])(\d+\.\d{2,})\s*(%?)", answer):
        value, digits = float(number), len(number.split(".")[1])
        if percent:
            value, digits = value / 100, digits + 2
        if not any(abs(value - s) <= 0.5 * 10 ** -digits + 1e-9 for s in seen):
            bad.append(number + percent)
    return bad


MODEL_WORDS = {"decision_tree": r"decision[ _]trees?", "random_forest": r"random[ _]forests?",
               "logistic_regression": r"logistic[ _]regression", "svc": r"svc|svm",
               "mlp": r"mlp"}


def models_named(request: str) -> list:
    return [m for m, words in MODEL_WORDS.items()
            if re.search(rf"\b({words})\b", request, re.IGNORECASE)]


def models_not_run(request: str, observations: list) -> list:
    """Models that the request names but no successful observation contains."""
    text = " ".join(observations)
    return [m for m in models_named(request) if f'"{m}"' not in text]


def wrong_significance(answer: str) -> list:
    """Statements whose wording contradicts the p-value they quote (alpha = 0.05)."""
    bad = []
    for part in re.split(r"\n|(?<=[a-z)])\.\s", answer):
        p_values = re.findall(r"p[_\- ]?values?\W*(?:of|is|=|:)?\W*(\d*\.\d+)", part, re.IGNORECASE)
        if len(p_values) != 1 or "signific" not in part.lower():
            continue
        denied = re.search(r"(\bnot\b|n't|\bno\b|insignific|non-?signific)", part, re.IGNORECASE)
        if (float(p_values[0]) < 0.05) == bool(denied):
            bad.append(part.strip())
    return bad


def tools_not_reported(request: str, calls: list, answer: str) -> list:
    """Tools named in the request whose latest result is not quoted in the answer."""
    silent = []
    for tool in AVAILABLE_TOOLS:
        done = [c["observation"] for c in calls if c["ok"] and c["tool"] == tool]
        if tool in request and done:
            scores = re.findall(r'(?:accuracy|recall|p_value|lead)": (\d\.\d+)', done[-1])
            if scores and not any(re.search(rf"(?<!\d){re.escape(x)}", answer) or
                                  f"{float(x) * 100:.2f}" in answer for x in scores):
                silent.append(tool)
    return silent


# -------------------------------------------------------------------- the loop
def run_agent_loop(user_query: str, max_iterations: int = 12, final_check=None,
                   log_path=None, verbose: bool = True, options: dict = None) -> dict:
    """Run the agent on one request.

    final_check(calls, answer) may return a message that says what is missing, with
    answer="" while the agent is still working. The message is shown to the model
    as a progress note and as the reason when a Final Answer is rejected.
    """
    lines = []

    def emit(text):
        lines.append(text)
        if verbose:
            print(text, flush=True)

    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    calls, llm_stats, rejections, stalled = [], [], 0, 0
    finish = False  # True: all work is done but the model keeps repeating a call
    note = ""  # latest correction from the controller; never becomes part of the history
    status, answer = "max_iterations_reached", None

    def missing_work(draft=""):
        """What the request still needs, or None."""
        if final_check and (message := final_check(calls, draft)):
            return message
        skipped = [t for t in AVAILABLE_TOOLS if t in user_query and
                   not any(c["ok"] and c["tool"] == t for c in calls)]
        if skipped:
            return (f"The user asked for {', '.join(skipped)}, which has not run successfully yet. "
                    f"Call {skipped[0]} now.")
        absent = models_not_run(user_query, [c["observation"] for c in calls if c["ok"]])
        if absent:
            return (f"The user asked for these models, but no Observation contains them yet: "
                    f"{', '.join(absent)}. Train {absent[0]} next.")
        # Small models misread scores when they compare by hand, so a comparison of
        # named models has to go through the paired test.
        named = models_named(user_query)
        if "compare" in user_query.lower() and len(named) > 1 and not any(
                c["ok"] and c["tool"] == "compare_models" for c in calls):
            return f"Call compare_models with the models {json.dumps(named)} before you answer."
        return None

    started = time.time()
    emit(f"Model: {MODEL_NAME}\nStarted: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
         f"User Query: {user_query}")

    for step in range(1, max_iterations + 1):
        # A stalled model tends to copy itself: sample more freely until it moves on.
        unstick = {"temperature": min(0.1 + 0.3 * stalled, 1.0), "seed": 42 + step} if stalled else {}
        raw = query_local_llm(prompt + note, **{**unstick, **(options or {})})
        llm_stats.append({"prompt_tokens": raw.get("prompt_eval_count", 0),
                          "output_tokens": raw.get("eval_count", 0),
                          "seconds": raw.get("total_duration", 0) / 1e9})
        text = raw.get("response", "").strip()
        if finish and "Final Answer:" not in text and "Action:" not in text:
            text = f"Final Answer: {text}"  # the cue in the prompt already opened the answer
        finish = False
        reply = parse_reply(text)
        emit(f"\n--- Step {step} ({llm_stats[-1]['seconds']:.1f} s, "
             f"{llm_stats[-1]['output_tokens']} tokens) ---\n{reply['text']}")
        keep_reply = True

        if reply["kind"] == "final":
            good = [c["observation"] for c in calls if c["ok"]]
            problem = None
            if not good:
                problem = "No tool has succeeded yet. Call a tool before giving a Final Answer."
            elif missing := missing_work(reply["answer"]):
                problem = missing
            elif bad := ungrounded_scores(reply["answer"], good):
                problem = (f"These numbers appear in no Observation: {bad}. Rewrite the Final "
                           "Answer and copy the numbers exactly from the Observations.")
            elif wrong := wrong_significance(reply["answer"]):
                problem = (f"This statement contradicts its p_value: '{wrong[0]}'. A lead is "
                           "statistically significant only if p_value is below 0.05. Write the "
                           "complete Final Answer again with this corrected.")
            elif silent := tools_not_reported(user_query, calls, reply["answer"]):
                problem = (f"The answer quotes no score from {', '.join(silent)}. Write the complete "
                           "Final Answer again and state which score belongs to which tool.")
            answer = reply["answer"]
            if problem is None:
                status = "completed"
                emit("\n>>> Task Completed Successfully!")
                break
            rejections += 1
            stalled, keep_reply = stalled + 1, False
            status = "unverified_answer"
            observation = f"FINAL ANSWER REJECTED: {problem}"
        elif reply["kind"] == "invalid":
            observation = f"ERROR [FORMAT] {reply['error']}"
            stalled += 1
        else:
            tool, args = reply["tool"], reply["args"]
            previous = next((c for c in calls if (c["tool"], c["args"]) == (tool, args)), None)
            if previous:
                stalled, keep_reply = stalled + 1, False
                observation = (f"ERROR [REPEATED_CALL] {tool} was already called with exactly these "
                               "arguments and ")
                if not previous["ok"]:
                    observation += "failed. Change the arguments."
                else:
                    observation += "succeeded; its result is above. "
                    observation += missing_work() or (
                        "If the results above answer the request, write the Final Answer now. "
                        "Otherwise do the next step.")
            else:
                t0 = time.time()
                outcome = execute_tool(tool, args)
                calls.append({"step": step, "tool": tool, "args": args,
                              "seconds": round(time.time() - t0, 2), **outcome})
                observation, stalled = outcome["observation"], 0
        emit(f"\nObservation: {observation}")
        # Repeated calls and rejected answers are logged, but the model sees only the
        # latest correction. A growing pile of them would invite it to copy them.
        if keep_reply:
            prompt += f"{reply['text']}\nObservation: {observation}\n"
            missing = missing_work() if reply["kind"] == "action" else None
            note = f"Progress note: {missing}\n" if missing else ""
            if note:
                emit(note.rstrip())
        else:
            note = f"\nObservation: {observation}\n"
            if reply["kind"] == "action" and stalled >= 2 and calls[-1]["ok"] and not missing_work():
                finish = True
                note = ("\nAll requested work is finished. Do not call a tool. Answer the User Query "
                        "now, using only the Observations above.\nThought: I have gathered all "
                        "necessary experimental data.\nFinal Answer:")
                emit("Controller: all work is finished, asking for the Final Answer.")

    errors = [c for c in calls if not c["ok"]]
    # Recovered: the same tool succeeds later. An invented tool counts as recovered
    # when the run still completes.
    recovered = [e for e in errors
                 if (e["error_type"] == "UNKNOWN_TOOL" and status == "completed")
                 or any(c["ok"] and c["tool"] == e["tool"] and c["step"] > e["step"]
                        for c in calls)]
    summary = {"status": status, "steps": len(llm_stats), "tool_calls": len(calls),
               "tool_errors": len(errors), "errors_recovered": len(recovered),
               "answers_rejected": rejections, "wall_seconds": round(time.time() - started, 1),
               "llm_seconds": round(sum(s["seconds"] for s in llm_stats), 1),
               "output_tokens": sum(s["output_tokens"] for s in llm_stats)}
    emit(f"\n=== Run summary ===\n{json.dumps(summary, indent=2)}")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**summary, "answer": answer, "calls": calls, "llm": llm_stats}


DEFAULT_TASK = ("Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
                "compare their accuracies, and recommend the best model for clinical screening.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local ReAct machine learning agent")
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--log", help="also write the trace to this file")
    a = parser.parse_args()
    run_agent_loop(a.task, a.max_iterations, log_path=a.log)
