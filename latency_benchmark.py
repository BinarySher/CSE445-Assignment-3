"""Latency of the local LLM in WSL2, taken from the timers Ollama returns.

    python latency_benchmark.py --device gpu
    python latency_benchmark.py --device cpu

Each prompt starts with a unique number, so Ollama cannot reuse its prompt cache.
"""
import argparse
import json
import statistics as st
import uuid
from pathlib import Path

import requests

from react_agent import MODEL_NAME, OLLAMA_URL, query_local_llm

SENTENCE = "The agent trains a classifier, reads the validation score and picks the next step. "
SIZES = {"short": 5, "medium": 35, "long": 100}  # sentences; about 16 tokens each
OUT = Path(__file__).parent / "results"


def measure(sentences, options):
    prompt = f"[{uuid.uuid4()}] " + SENTENCE * sentences + "\nWrite a long story about this agent."
    r = query_local_llm(prompt, num_predict=64, stop=[], **options)
    ns = 1e9
    return {"prompt_tokens": r["prompt_eval_count"], "output_tokens": r["eval_count"],
            "ttft_s": (r["load_duration"] + r["prompt_eval_duration"]) / ns,
            "prompt_tps": r["prompt_eval_count"] / r["prompt_eval_duration"] * ns,
            "output_tps": r["eval_count"] / r["eval_duration"] * ns,
            "total_s": r["total_duration"] / ns}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                    help="gpu: Ollama decides the offload; cpu: num_gpu=0")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    options = {"num_gpu": 0} if a.device == "cpu" else {}
    api = OLLAMA_URL.rsplit("/", 1)[0]
    requests.post(OLLAMA_URL, json={"model": MODEL_NAME, "keep_alive": 0}, timeout=60)  # unload
    cold = query_local_llm("Hi", num_predict=1, **options)["load_duration"] / 1e9
    loaded = requests.get(f"{api}/ps", timeout=10).json()["models"][0]
    report = {"model": MODEL_NAME, "device": a.device, "repeats": a.repeats, "num_ctx": 8192,
              "ollama": requests.get(f"{api}/version", timeout=10).json()["version"],
              "load_s": cold, "size_gb": loaded["size"] / 1e9,
              "gpu_fraction": loaded["size_vram"] / loaded["size"], "sizes": {}}
    print(f"{MODEL_NAME} on {a.device}: load {cold:.1f} s, "
          f"{report['gpu_fraction']:.0%} of {report['size_gb']:.1f} GB on the GPU")
    for name, sentences in SIZES.items():
        runs = [measure(sentences, options) for _ in range(a.repeats)]
        stats = {k: {"mean": st.mean(r[k] for r in runs), "std": st.stdev(r[k] for r in runs)}
                 for k in runs[0]}
        report["sizes"][name] = stats
        print(f"{name:<7} prompt={stats['prompt_tokens']['mean']:.0f} tok  "
              + "  ".join(f"{k}={stats[k]['mean']:.2f}+/-{stats[k]['std']:.2f}"
                          for k in ("ttft_s", "prompt_tps", "output_tps", "total_s")), flush=True)
    # Unload again: later requests would otherwise reuse the CPU-only instance.
    requests.post(OLLAMA_URL, json={"model": MODEL_NAME, "keep_alive": 0}, timeout=60)
    OUT.mkdir(exist_ok=True)
    (OUT / f"latency_{a.device}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
