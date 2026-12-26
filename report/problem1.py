"""Builds Problem1_Solutions.pdf from the saved Q-learning run."""
import json

from pdf_common import (ROOT, build, bullets, code, equation, figure, h, header, p, table)

STATES = ["(0,0)", "(0,1)", "(1,0)", "(1,1) goal"]


def story(name, sid):
    r = json.loads((ROOT / "problem1/outputs/results.json").read_text(encoding="utf-8"))
    q, star, visits, fixed = r["q"], r["q_star"], r["visits"], r["visits_fixed"]
    source = (ROOT / "problem1/q_learning.py").read_text(encoding="utf-8")
    learn = source[source.index("def step("):source.index("def optimal_q")].rstrip()
    late = sum(r["steps"][-100:]) / 100
    s = header("Problem 1: Q-Learning in a 2×2 GridWorld",
               "CSE 445 Machine Learning, Assignment 3, Fall 2025, North South University", name, sid)

    s += [h("a) Definitions")]
    s += bullets([
        "<b>State:</b> what the agent knows about its situation when it has to choose a move. In this grid that is "
        "just the cell it is standing on, such as (0,0).",
        "<b>Action:</b> one of the moves the agent can make in a state. Here they are UP, DOWN, LEFT and RIGHT. "
        "Walking into a wall is allowed, but the agent stays where it was.",
        "<b>Reward:</b> the number the environment gives back after each action. It only scores that single step. "
        "In this problem entering (1,1) gives +1 and every other move gives 0.",
        "<b>Policy:</b> the agent's rule for picking an action in each state, either a fixed choice or a set of "
        "probabilities. The optimal policy π* is the one with the largest expected discounted sum of rewards [1]."])

    s += [h("b) Size of the problem"),
          p("The grid has 2 × 2 = <b>4 states</b>. Three are non-terminal, and (1,1) is the terminal goal. With "
            "<b>4 actions</b> per state, the Q-table has <b>4 × 4 = 16 entries</b>. Only 12 of them are ever learned, since "
            "the agent takes no action from the goal and that row stays at 0.")]

    s += [h("c) The Q-learning update"),
          equation(r"Q(s,a)\ \leftarrow\ Q(s,a)+\alpha\,[\,r+\gamma\,\max_{a'}Q(s',a')-Q(s,a)\,]"),
          table([["Term", "Role"],
                 ["Q(s, a)", "The agent's current estimate of what taking a in s is worth, as a discounted return, if it acts greedily afterwards."],
                 ["α (0.1)", "Learning rate: how much of the error is corrected in one update. At 0 nothing is learned, and at 1 the old value is thrown away."],
                 ["r", "The reward seen on this one transition."],
                 ["γ (0.9)", "Discount factor. A reward that comes k steps later is multiplied by γ<super>k</super>, so shorter paths score higher."],
                 ["max<sub>a′</sub> Q(s′, a′)", "The best value the agent currently estimates for the next state, or 0 if s′ is terminal. The maximum is used "
                  "even when the agent then plays a different action, which is why Q-learning is called off-policy [2, 3]."],
                 ["r + γ max Q(s′, a′)", "The target, an estimate of the return that looks one step ahead."],
                 ["target − Q(s, a)", "The temporal-difference error. Once Q satisfies the Bellman optimality equation, it averages 0."],
                 ["ε (not in the equation)", "Exploration rate of the ε-greedy rule. It affects which pairs (s, a) get updated in the first place."]],
                [0.24, 0.76])]

    s += [h("d) Implementation and learned Q-table"),
          p("This is the main part of <font name='Mono' size='8'>problem1/q_learning.py</font>. The Q-table starts at zero and is "
            "trained for 500 episodes with α = 0.1 and γ = 0.9. Exploration decays as ε = max(0.1, 0.99<super>episode</super>). "
            "Coordinates follow the figure in the assignment, so RIGHT increases the first index and UP increases the second."),
          code(learn),
          table([["State", "UP", "DOWN", "LEFT", "RIGHT"]] +
                [[STATES[i]] + [f"<b>{v:.4f}</b>" if v == max(row) and v > 0 else f"{v:.4f}" for v in row]
                 for i, row in enumerate(q)], [0.24, 0.19, 0.19, 0.19, 0.19],
                "Table 1. Final learned Q-table after 500 episodes (seed 42). The largest value of each row is bold."),
          figure("q_learning_curve.png", "Figure 1. Steps per episode. Since every episode ends at the goal, the total reward is "
                 f"always 1 and only the step count shows learning. The last 100 episodes average {late:.2f} steps. The "
                 "shortest path is 2; the rest is the 10 % exploration that remains.", 0.8)]

    s += [h("e) Optimal policy and check against theory"),
          table([["State", "π*(s) from the Q-table", "Learned max Q", "Theory γ<super>k</super>", "Difference"],
                 ["(0,0)", "RIGHT (UP is equally good in theory)", f"{max(q[0]):.4f}", "γ<super>1</super> = 0.9", f"{0.9 - max(q[0]):.4f}"],
                 ["(0,1)", "RIGHT", f"{max(q[1]):.4f}", "γ<super>0</super> = 1.0", f"{1 - max(q[1]):.4f}"],
                 ["(1,0)", "UP", f"{max(q[2]):.4f}", "γ<super>0</super> = 1.0", f"{1 - max(q[2]):.4f}"]],
                [0.12, 0.36, 0.18, 0.18, 0.16],
                "Table 2. k is the number of steps taken before the rewarded step."),
          p("From (0,0) the agent goes RIGHT and then UP, and both values on this path agree with γ<super>k</super> to four "
            "decimals. Going UP and then RIGHT is just as short because the grid is symmetric, so both actions are optimal in "
            "(0,0). Q-learning only has to settle on one of them."),
          p(f"Away from that path, some values have not converged yet, and the visit counts show why. When the target is always 1, "
            f"the error left after n visits is (1 − α)<super>n</super>. The agent took RIGHT in (0,1) only "
            f"{visits[1][3]} times, so I expect 1 − 0.9<super>{visits[1][3]}</super> = {1 - 0.9 ** visits[1][3]:.4f}, which is exactly the value it "
            f"learned. In the same way, Q((0,0), UP) = {q[0][0]:.4f} is still short of 0.9 after {visits[0][0]} visits. Table 3 "
            f"gives the exact values from value iteration for comparison."),
          table([["State", "UP", "DOWN", "LEFT", "RIGHT"]] +
                [[STATES[i]] + [f"{v:.2f}" for v in row] for i, row in enumerate(star[:3])],
                [0.24, 0.19, 0.19, 0.19, 0.19], "Table 3. Theoretical Q*(s, a)."),
          p(f"The full table is only guaranteed to converge if every pair keeps being visited and α shrinks suitably [2]. "
            f"To see how much exploration matters, I also ran it with ε fixed at 0.1. That run found the other shortest path and "
            f"visited (1,0) only {sum(fixed[2])} times, which left three of the four entries in that row at zero. Its policy was "
            "still optimal along its path, but more of the table was missing, so the main run uses decaying ε.")]

    s += [h("References"),
          p("[1] R. S. Sutton and A. G. Barto, <i>Reinforcement Learning: An Introduction</i>, 2nd ed. MIT Press, 2018."),
          p("[2] C. J. C. H. Watkins and P. Dayan, “Q-learning,” <i>Machine Learning</i>, vol. 8, pp. 279–292, 1992."),
          p("[3] S. Raschka, Y. Liu and V. Mirjalili, <i>Machine Learning with PyTorch and Scikit-Learn</i>. Packt, 2022."),
          p("[4] Anthropic, <i>Claude Code</i>, AI coding assistant, 2026. Used for the code and the first draft of these answers.")]
    return s


def main(name="", sid=""):
    build(ROOT / "Problem1_Solutions.pdf", story(name, sid), "CSE 445 Assignment 3, Problem 1")
