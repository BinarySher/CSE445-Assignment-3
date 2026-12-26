# CSE 445 Assignment 3: Q-learning and a local AI agent for machine learning

North South University, CSE 445 Machine Learning, Fall 2025

This repository has two parts:

1. **Q-learning.** A small program learns the shortest path through a 2×2 grid by trial and error.
2. **A machine learning agent.** You ask a question in plain English, such as "Which model works best on this dataset?" A small language model on your own computer decides which experiments to run, runs them, and writes the answer. After the initial downloads, no cloud service is involved.

**Grading this?** Start with [For the grader](#for-the-grader). You can review everything without installing anything.  
**Want to try it?** Go to [Run it yourself](#run-it-yourself).  
**New to Linux or to this project?** Follow [How_to_run.md](How_to_run.md), which explains every step.

## For the grader

| What was asked for | Where it is |
|---|---|
| Problem 1, answers (a) to (e) | `Problem1_Solutions.pdf`, submitted on Canvas |
| Problem 1, code and output | [q_learning.py](problem1/q_learning.py), [training_output.txt](problem1/outputs/training_output.txt) |
| Problem 2, technical report (4 pages) | `Technical_Report.pdf`, submitted on Canvas |
| Problem 2, code | [ml_tools.py](ml_tools.py), [react_agent.py](react_agent.py), [benchmark_runner.py](benchmark_runner.py) |
| Problem 2, package list | [requirements.txt](requirements.txt) |
| Problem 2, execution logs (6) | [logs/](logs/) |

If you only open one log, make it [04_self_healing_shape.log](logs/04_self_healing_shape.log). It is short, and it shows the agent hitting an error and fixing it. [06_benchmark_3x2.log](logs/06_benchmark_3x2.log) has the full comparison of 3 algorithms on 2 datasets.

## Main results

**Problem 1.** The agent learned a shortest path from start to goal, which takes 2 steps. The values along that path match the theory (0.9 and 1.0).

**Problem 2.** I ran six different requests four times each. All 24 runs finished, and the agent recovered from all 14 tool errors by itself.

This is the average accuracy of each model over 50 test folds. These numbers come from a separate run without the language model:

| Model | Wine | Breast cancer |
|---|---|---|
| Logistic regression | 98.3 % | 97.9 % |
| SVM | 98.2 % | 97.6 % |
| Deep neural network | 98.1 % | 97.2 % |
| Random forest | 98.1 % | 95.9 % |
| Decision tree | 90.5 % | 93.0 % |

Logistic regression comes first, but its lead over the next three models is too small to be statistically significant.

### Known limits

- The agent's numbers are real, but its sentences are sometimes wrong. All runs of requests 2, 3 and 4 contain at least one false or unsupported statement. For example, log 2 quotes a p-value that belongs to a different comparison. The benchmark tables are correct, but one repeat draws a wrong conclusion from them.
- The agent gets help. After each step, a note can tell it which requested experiment is still missing.

Section 6 of the technical report covers these limits in more detail.

## How the agent works

The agent repeats a loop called ReAct (reason, then act):

1. **Think.** The language model (`llama3.2:3b`) decides what to do next.
2. **Act.** It picks one tool, for example "train a random forest on wine".
3. **Observe.** The program runs the tool and shows the model the result.
4. **Repeat** until the work is done, then write the final answer.

![Diagram of the agent loop: the request goes to the language model, its reply is parsed, the chosen tool runs, and the result or error goes back to the model](report/figures/architecture.png)

Small language models make mistakes, so the program watches for them:

- **When a tool fails,** the model gets the error and a hint, then tries again.
- **When the model repeats itself,** the repeated call is blocked.
- **When the final answer has a problem,** it is sent back. This happens if requested work is missing, if a score never appeared in the results, or if a result is called significant when it isn't.

Here is a real example, shortened from [log 4](logs/04_self_healing_shape.log). The request asks for 20 components on purpose, although the wine dataset has only 13 features:

```text
Action:       reduce_features {"dataset_name": "wine", "method": "pca", "n_components": 20}
Observation:  ERROR [SHAPE_MISMATCH] ... dataset 'wine' has only 13 features. Use a value between 1 and 13.
Thought:      ... I will lower the n_components value to a value between 1 and 13 ...
Action:       reduce_features {"dataset_name": "wine", "method": "pca", "n_components": 5}
Observation:  {"features_after": 5, "cv_mean_accuracy": 0.9778, ...}
```

### Tools the agent can use

| Tool | What it does |
|---|---|
| `load_dataset_summary` | Describes a dataset: size, features, classes, missing values |
| `train_sklearn_model` | Trains a decision tree, logistic regression or random forest |
| `train_pytorch_mlp` | Trains a simple neural network |
| `train_deep_classifier` | Trains a deeper neural network with dropout and batch normalization |
| `tune_hyperparameters` | Searches for the best settings of an SVM or decision tree |
| `reduce_features` | Cuts down the number of features (PCA or feature selection) |
| `compare_models` | Checks whether one model is really better than another (corrected t-test) |

## Run it yourself

You need Windows with WSL2 (Linux inside Windows) and a few GB of free disk space. A graphics card helps but isn't required; without one, the agent is much slower.

**Step 1. Install Ubuntu.** Skip this if you already have it. In PowerShell:

```powershell
wsl --install -d Ubuntu-22.04
```

**Step 2. Set up the project.** Open Ubuntu, go to this folder with `cd`, and run the line below. It installs the Python packages, Ollama (the program that runs the language model) and the model itself, a 2 GB download. It will ask for your Ubuntu password.

```bash
bash setup_wsl.sh
```

**Step 3. Turn on the Python environment.** Do this every time you open a new Ubuntu window.

```bash
source ~/cse445_agent/venv/bin/activate
```

**Step 4. Ask the agent something.**

```bash
python react_agent.py "How many samples and classes does the wine dataset have?"
```

You will see each thought, action and result, then the final answer. The first request can take a minute or more while the model loads.

### Other things to run

| Command | What it does |
|---|---|
| `python problem1/q_learning.py` | Runs Problem 1 |
| `python -m pytest tests` | Runs the 42 tests (the language model isn't needed) |
| `python benchmark_runner.py --list` | Lists the six logged requests |
| `python benchmark_runner.py --trace benchmark` | Runs the 3 algorithms × 2 datasets benchmark again |
| `python benchmark_runner.py --trace all` | Runs all six requests again |
| `python benchmark_runner.py --reliability all` | Runs each request with 3 other random seeds |
| `python benchmark_runner.py --stats` | Recalculates the accuracy table above |
| `python latency_benchmark.py --device gpu` | Measures the model's speed (or use `--device cpu`) |
| `python report/build_reports.py --name "Your Name" --id 1234567` | Builds both PDFs again |

The benchmark, latency and report commands replace the saved files in `logs/`, `results/` or the PDFs. Run one command at a time, because other work slows the model down and distorts the timings.

### If something goes wrong

| Problem | What to do |
|---|---|
| The agent can't connect to Ollama | Start it with `ollama serve` in a second Ubuntu window |
| `python` or a package isn't found | Repeat step 3 |
| Ollama uses a different port | `export OLLAMA_URL=http://127.0.0.1:11435/api/generate` (use your port) |
| You want another model | Download it with `ollama pull <name>`, then `export OLLAMA_MODEL=<name>` |

## What's in each folder

| Folder | Contents |
|---|---|
| `problem1/` | Q-learning code and its output |
| `logs/` | Six agent runs, plus the repeats in `logs/reliability/` |
| `results/` | Raw numbers behind the report's tables |
| `report/` | Code and figures that build the two PDFs |
| `tests/` | Automated tests |

## AI assistance

The code and the report drafts were produced with Claude Code (Anthropic).
