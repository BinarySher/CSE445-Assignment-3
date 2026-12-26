# How to run this project

This guide is for someone who has never seen this project and has never used Linux. Follow the steps in order.

## What this project is

It has two parts:

1. **Q-learning:** a small program that learns the shortest path through a 2×2 grid.
2. **AI agent:** you type a question about a dataset in plain English. An AI model on your own computer picks experiments, runs them and writes an answer.

You don't have to run anything just to read the results. Open `Problem1_Solutions.pdf` and `Technical_Report.pdf` (submitted on Canvas).

## What you need

- A Windows 10 or 11 computer with 8 GB of memory or more
- About 10 GB of free disk space
- Internet for the setup
- About 30 minutes, most of it waiting for downloads

A graphics card makes the AI faster, but it isn't required.

---

## Part A: Set up (only once)

### Step 1. Install Ubuntu

Ubuntu is a Linux system. It runs inside Windows and doesn't change your normal Windows.

1. Click **Start**, type `PowerShell`, right-click **Windows PowerShell** and choose **Run as administrator**.
2. Copy this line, paste it into the window (right-click pastes) and press **Enter**:

   ```powershell
   wsl --install -d Ubuntu-22.04
   ```

3. Restart the computer if it asks you to.
4. Click **Start**, type `Ubuntu` and open **Ubuntu 22.04**.
5. The first time, it asks you to make up a username and a password. **Nothing appears on the screen while you type the password. That is normal.** Remember it, because you need it in step 3.

### Step 2. Go to the project folder

1. Put the project folder somewhere simple, such as `C:\cse445`. If you received a ZIP file, right-click it and choose **Extract All** first.
2. In the **Ubuntu** window, type `cd` followed by the folder's address. Linux writes Windows addresses differently:

   | Folder in Windows | What to type in Ubuntu |
   |---|---|
   | `C:\cse445` | `cd "/mnt/c/cse445"` |
   | `D:\Local LLM ML Agent` | `cd "/mnt/d/Local LLM ML Agent"` |

   `C:` becomes `/mnt/c`, every `\` becomes `/`, and the quotation marks are needed if the name has spaces.

3. Check that you are in the right place:

   ```bash
   ls
   ```

   You should see `README.md`, `react_agent.py` and `setup_wsl.sh` in the list. If you don't, look for the folder that contains them and `cd` into that one.

### Step 3. Install everything

```bash
bash setup_wsl.sh
```

Type your Ubuntu password when it asks. The script installs the Python packages, Ollama (the program that runs the AI model) and the model itself, which is a 2 GB download. It takes 10 to 20 minutes on a normal connection, and it can look stuck for a while. Leave the window open.

It is finished when you see a line that starts with:

```text
Ready. Next: ...
```

If it stops with an error, check your internet connection and run the same command again. It is safe to repeat.

---

## Part B: Run it (every time)

### Step 4. Get ready

Open **Ubuntu** and type these two lines. Use your own folder address in the first one.

```bash
cd "/mnt/c/cse445"
source ~/cse445_agent/venv/bin/activate
```

`(venv)` now appears at the start of the line. If you don't see it, the commands below won't work.

### Step 5. Run Problem 1 (Q-learning)

```bash
python problem1/q_learning.py
```

It takes a few seconds and prints several tables. Look for these lines near the end of the first part:

```text
Greedy policy (ties listed)
  pi*(0,0) = RIGHT         V = 0.9000   theory = 0.9000
```

This means the best move from the start is RIGHT.

### Step 6. Run Problem 2 (the AI agent)

First check that Ollama is running:

```bash
curl http://127.0.0.1:11434/api/version
```

If you see something like `{"version":"0.32.15"}`, carry on. If you see `Connection refused`, open a **second** Ubuntu window, type `ollama serve`, leave that window open and come back to the first one.

Now ask the agent a question:

```bash
python react_agent.py "How many samples and classes does the wine dataset have?"
```

**The first question can take a minute or more** while the model loads. Later ones are faster. The end looks like this:

```text
Thought: I have gathered all necessary experimental data.
Final Answer: The wine dataset has 178 samples and 3 classes.

>>> Task Completed Successfully!
```

What the words mean:

| Word | Meaning |
|---|---|
| Thought | What the AI plans to do |
| Action | The tool it chose |
| Observation | The result of that tool |
| Final Answer | The answer to your question |

The AI's wording may differ a little each time. An `ERROR` in the middle is not a problem: the agent is built to read errors and try again.

### Step 7. More questions to try

The agent knows three datasets: `iris` (flowers), `wine` and `breast_cancer`.

```bash
python react_agent.py "Train a random forest on iris and report the accuracy."
python react_agent.py "Tune a decision tree on wine and report the CV score."
python react_agent.py
```

The last one, without a question, runs the example task from the assignment: it compares two models on the breast cancer data.

### Step 8. Check that everything works

```bash
python -m pytest tests
```

After about half a minute, the last line should say `42 passed`.

### When you are done

Close the Ubuntu windows. Next time, start from step 4.

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `wsl` is not recognized | Update Windows, then try step 1 again |
| An error about virtualization | Turn on "Virtualization" in the computer's BIOS settings. Search the web for your computer's model and "enable virtualization" |
| `No such file or directory` | You are in the wrong folder. Repeat step 2 |
| `python: command not found` or `No module named ...` | You skipped the `source` line. Repeat step 4 |
| `Connection refused` or another connection error | Ollama isn't running. Type `ollama serve` in a second Ubuntu window |
| `address already in use` after `ollama serve` | Ollama is already running. Carry on |
| `model "llama3.2:3b" not found` | Type `ollama pull llama3.2:3b` |
| The agent is very slow | Close other programs. Without a graphics card, answers can take several minutes |
| You want to stop a running command | Press **Ctrl + C** |

## Commands that replace saved results

The six runs described in the report are saved in `logs/` and `results/`. These commands overwrite saved files, so make a copy of the project folder first:

- `python benchmark_runner.py` with `--trace`, `--reliability` or `--stats`
- `python latency_benchmark.py`
- `python report/build_reports.py`, which rebuilds both PDFs. Without `--name` and `--id`, the name and ID lines come out blank.

Everything in steps 5 to 8 is safe to run.

## Where to look next

| File | What it is |
|---|---|
| `README.md` | Overview, main results and all commands |
| `Problem1_Solutions.pdf` | Answers to Problem 1 (submitted on Canvas) |
| `Technical_Report.pdf` | How the agent works, its results and its limits (submitted on Canvas) |
| `react_agent.py` | The agent |
| `ml_tools.py` | The machine learning tools the agent uses |
| `logs/` | Six saved runs to read without running anything |
