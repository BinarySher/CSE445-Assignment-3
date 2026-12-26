"""Problem 1(d)-(e): tabular Q-learning in the 2x2 GridWorld.

Coordinates follow the figure in the assignment sheet:

        (0,1)  (1,1) <- goal, +1
        (0,0)  (1,0)
        start

so RIGHT increases the first index and UP increases the second one.

Run:  python problem1/q_learning.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
START, GOAL = (0, 0), (1, 1)
S_IDX = {s: i for i, s in enumerate(STATES)}
OUT_DIR = Path(__file__).parent / "outputs"


def step(state, action):
    """Environment transition. Returns (next_state, reward, done)."""
    dx, dy = MOVES[action]
    nxt = (state[0] + dx, state[1] + dy)
    if nxt not in S_IDX:  # off the grid: stay where we are
        nxt = state
    done = nxt == GOAL
    return nxt, (1.0 if done else 0.0), done


def epsilon_greedy(q_row, eps, rng):
    """Random action with probability eps, otherwise greedy (random tie-break)."""
    if rng.random() < eps:
        return int(rng.integers(len(ACTIONS)))
    return int(rng.choice(np.flatnonzero(q_row == q_row.max())))


def train(episodes=500, alpha=0.1, gamma=0.9, eps_start=1.0, eps_min=0.1,
          eps_decay=0.99, seed=42):
    """Q-learning. For a constant epsilon use eps_start == eps_min."""
    rng = np.random.default_rng(seed)
    q = np.zeros((len(STATES), len(ACTIONS)))        # requirement 1
    visits = np.zeros_like(q, dtype=int)
    steps_log, reward_log = [], []
    for ep in range(episodes):                       # requirement 3
        eps = max(eps_min, eps_start * eps_decay ** ep)
        s, done, steps, total = START, False, 0, 0.0
        while not done:
            a = epsilon_greedy(q[S_IDX[s]], eps, rng)  # requirement 2
            s2, r, done = step(s, ACTIONS[a])
            # The goal is terminal, so there is no future value beyond it.
            target = r if done else r + gamma * q[S_IDX[s2]].max()
            q[S_IDX[s], a] += alpha * (target - q[S_IDX[s], a])
            visits[S_IDX[s], a] += 1
            s, steps, total = s2, steps + 1, total + r
        steps_log.append(steps)
        reward_log.append(total)
    return q, visits, steps_log, reward_log


def optimal_q(gamma=0.9, tol=1e-12):
    """Exact Q* by value iteration on the known model (reference only)."""
    q = np.zeros((len(STATES), len(ACTIONS)))
    while True:
        new = np.zeros_like(q)
        for s in STATES[:-1]:
            for a, name in enumerate(ACTIONS):
                s2, r, done = step(s, name)
                new[S_IDX[s], a] = r if done else r + gamma * q[S_IDX[s2]].max()
        if np.abs(new - q).max() < tol:
            return new
        q = new


def greedy_policy(q, tol=1e-2):
    """All actions whose value is within tol of the best one."""
    return {s: [ACTIONS[a] for a in np.flatnonzero(q[S_IDX[s]] >= q[S_IDX[s]].max() - tol)]
            for s in STATES if s != GOAL}


def format_q(q, title):
    lines = [title, f"{'State':<14}" + "".join(f"{a:>9}" for a in ACTIONS)]
    for s in STATES:
        tag = " goal" if s == GOAL else ""
        lines.append(f"{str(s) + tag:<14}" + "".join(f"{v:9.4f}" for v in q[S_IDX[s]]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    q_star = optimal_q()
    runs = {
        "decaying": train(args.episodes, seed=args.seed),
        "fixed": train(args.episodes, eps_start=0.1, eps_min=0.1, seed=args.seed),
    }
    q, visits, steps, rewards = runs["decaying"]
    out = [
        f"Q-learning, 2x2 GridWorld | episodes={args.episodes} alpha=0.1 gamma=0.9 seed={args.seed}",
        "Main run: epsilon = max(0.1, 0.99^episode)", "",
        "Episode block   mean steps   mean reward",
    ]
    for i in range(0, args.episodes, 100):
        out.append(f"{i + 1:>4}-{min(i + 100, args.episodes):<9}{np.mean(steps[i:i + 100]):>9.2f}"
                   f"{np.mean(rewards[i:i + 100]):>13.2f}")
    out += ["", format_q(q, "Final learned Q-table (decaying epsilon)"), "",
            format_q(q_star, "Theoretical Q* (value iteration)"), "",
            format_q(np.abs(q - q_star), "Absolute error |Q - Q*|"), "",
            format_q(visits.astype(float), "Visit counts"), "", "Greedy policy (ties listed)"]
    for s, acts in greedy_policy(q).items():
        out.append(f"  pi*({s[0]},{s[1]}) = {' or '.join(acts):<13} V = {q[S_IDX[s]].max():.4f}"
                   f"   theory = {q_star[S_IDX[s]].max():.4f}")
    qf, vf, sf, _ = runs["fixed"]
    out += ["", format_q(qf, "Comparison run: Q-table with constant epsilon = 0.1"), "",
            format_q(vf.astype(float), "Visit counts, constant epsilon = 0.1"),
            f"Mean steps, last 100 episodes: decaying {np.mean(steps[-100:]):.2f}, "
            f"constant {np.mean(sf[-100:]):.2f}"]
    text = "\n".join(out)
    print(text)

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "training_output.txt").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / "results.json").write_text(json.dumps({
        "q": q.tolist(), "q_star": q_star.tolist(), "visits": visits.tolist(),
        "steps": steps, "q_fixed": qf.tolist(), "steps_fixed": sf,
        "visits_fixed": vf.tolist()}), encoding="utf-8")


if __name__ == "__main__":
    main()
