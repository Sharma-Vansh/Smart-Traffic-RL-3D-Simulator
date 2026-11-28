"""
Benchmark & Problem Statement Evaluation Script
1. Verifies the Exact Problem Statement Example: [A=30, B=10, C=20, D=5]
2. Verifies Emergency Ambulance Preemption on any line
3. Verifies Night / Low-Traffic Yellow Blinker Mode
4. Benchmarks Fixed-Time (A=30s, B=30s, C=30s, D=30s) vs Trained DQN & Q-Learning
"""

import csv
import json
import os

from src.traffic_env import DIRECTIONS, TrafficJunctionEnv, compute_dynamic_green_time
from src.dqn_agent import DQNAgent
from src.q_learning_agent import QLearningAgent
from src.baseline import FixedTimeController


def evaluate_problem_statement_scenario(dqn_agent):
    """
    Tests the exact table from the user's Problem Statement:
      Direction A: 30 vehicles waiting (Fixed timer = 30s)
      Direction B: 10 vehicles waiting (Fixed timer = 30s)
      Direction C: 20 vehicles waiting (Fixed timer = 30s)
      Direction D:  5 vehicles waiting (Fixed timer = 30s)
    """
    print("=" * 75)
    print("1. PROBLEM STATEMENT SCENARIO VERIFICATION: [A=30, B=10, C=20, D=5]")
    print("=" * 75)

    env = TrafficJunctionEnv(max_steps=10, seed=101)
    state, _ = env.reset(preset="problem_statement")
    decision = dqn_agent.explain_decision(state)

    print(f"Initial Camera Vehicle Counts: A=30 | B=10 | C=20 | D=5 (Total = 65 vehicles)")
    print(f"RL Model Headline Decision   : {decision['headline']}")
    print("\nRL Priority Schedule vs Fixed-Time (30s each):")
    print(f"{'Priority Rank':<15} | {'Direction':<12} | {'Vehicles':<10} | {'Fixed Timer':<13} | {'RL Dynamic Green':<18} | {'Q-Value':<8}")
    print("-" * 86)
    for item in decision["priority_schedule"]:
        print(
            f"#{item['rank']:<14} | "
            f"Direction {item['direction']:<2} | "
            f"{item['vehicles']:<10} | "
            f"{'30 sec':<13} | "
            f"{str(item['allocated_green_sec']) + ' sec':<18} | "
            f"{item['q_value']:<8.2f}"
        )
    print("-" * 86)
    return decision


def evaluate_special_modes(dqn_agent):
    print("\n" + "=" * 75)
    print("2. SPECIAL FEATURES VERIFICATION: AMBULANCE PRIORITY & BLINKER MODE")
    print("=" * 75)

    env = TrafficJunctionEnv(max_steps=10, seed=101)

    # Test A: Ambulance on Line B even when Line A has more cars (A=28, B=14 + Ambulance, C=22, D=8)
    state_amb, _ = env.reset(preset="ambulance_emergency")
    dec_amb = dqn_agent.explain_decision(state_amb)
    print(f"[Ambulance Test] Counts: A=28, B=14 (AMBULANCE!), C=22, D=8")
    print(f" -> Selected Action: {dec_amb['headline']} (Mode: {dec_amb['mode']})")

    # Test B: Night / Low Traffic Blinker Mode (A=1, B=0, C=1, D=0)
    state_blink, _ = env.reset(preset="night_blinker")
    dec_blink = dqn_agent.explain_decision(state_blink)
    print(f"[Night Blinker Test] Counts: A=1, B=0, C=1, D=0")
    print(f" -> Selected Action: {dec_blink['headline']} (Mode: {dec_blink['mode']})")

    return {"ambulance_test": dec_amb, "blinker_test": dec_blink}


def run_benchmark_comparison(steps=50):
    os.makedirs("results", exist_ok=True)

    dqn = DQNAgent(state_dim=13, action_dim=5)
    dqn.load("results/dqn_model.json")

    qlearn = QLearningAgent(num_actions=5)
    qlearn.load("results/q_table.json")

    fixed = FixedTimeController(fixed_green_sec=30)

    # Run Fixed-Time Baseline (30s each: A -> B -> C -> D)
    env_fixed = TrafficJunctionEnv(max_steps=steps, seed=777)
    s_f, _ = env_fixed.reset(preset="problem_statement")
    fixed.reset()
    fixed_queues, fixed_waits, fixed_cleared = [], [], 0

    for _ in range(steps):
        act = fixed.select_action(s_f)
        s_f, _, _, _, info_f = env_fixed.step(act, fixed_green_duration=30)
        fixed_queues.append(info_f["total_queue"])
        fixed_waits.append(info_f["avg_waiting_time"])
        fixed_cleared += info_f["vehicles_cleared"]

    # Run Trained DQN Agent
    env_dqn = TrafficJunctionEnv(max_steps=steps, seed=777)
    s_d, _ = env_dqn.reset(preset="problem_statement")
    dqn_queues, dqn_waits, dqn_cleared = [], [], 0

    for _ in range(steps):
        act = dqn.select_action(s_d, explore=False)
        s_d, _, _, _, info_d = env_dqn.step(act)
        dqn_queues.append(info_d["total_queue"])
        dqn_waits.append(info_d["avg_waiting_time"])
        dqn_cleared += info_d["vehicles_cleared"]

    # Run Trained Tabular Q-Learning Agent
    env_ql = TrafficJunctionEnv(max_steps=steps, seed=777)
    s_q, _ = env_ql.reset(preset="problem_statement")
    ql_queues, ql_waits, ql_cleared = [], [], 0

    for _ in range(steps):
        act = qlearn.select_action(s_q, explore=False)
        s_q, _, _, _, info_q = env_ql.step(act)
        ql_queues.append(info_q["total_queue"])
        ql_waits.append(info_q["avg_waiting_time"])
        ql_cleared += info_q["vehicles_cleared"]

    # Save step-by-step comparison CSV
    rows = []
    for i in range(steps):
        rows.append({
            "step": i + 1,
            "fixed_queue": fixed_queues[i],
            "dqn_queue": dqn_queues[i],
            "qlearning_queue": ql_queues[i],
            "fixed_wait": round(fixed_waits[i], 2),
            "dqn_wait": round(dqn_waits[i], 2),
            "qlearning_wait": round(ql_waits[i], 2)
        })

    csv_out = "results/dqn_eval_comparison.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_fq = sum(fixed_queues) / steps
    avg_dq = sum(dqn_queues) / steps
    avg_qq = sum(ql_queues) / steps

    avg_fw = sum(fixed_waits) / steps
    avg_dw = sum(dqn_waits) / steps
    avg_qw = sum(ql_waits) / steps

    dqn_q_imp = ((avg_fq - avg_dq) / max(avg_fq, 1e-5)) * 100.0
    dqn_w_imp = ((avg_fw - avg_dw) / max(avg_fw, 1e-5)) * 100.0
    ql_q_imp = ((avg_fq - avg_qq) / max(avg_fq, 1e-5)) * 100.0
    ql_w_imp = ((avg_fw - avg_qw) / max(avg_fw, 1e-5)) * 100.0

    print("\n" + "=" * 75)
    print("3. OVERALL BENCHMARK RESULTS (50 DECISION CYCLES)")
    print("=" * 75)
    print(f"{'Metric':<26} | {'Fixed (30s)':<13} | {'Q-Learning':<15} | {'DQN (Ours)':<15}")
    print("-" * 75)
    print(f"{'Avg Waiting Vehicles':<26} | {avg_fq:<13.2f} | {avg_qq:<6.2f} ({ql_q_imp:+.1f}%) | {avg_dq:<6.2f} ({dqn_q_imp:+.1f}%)")
    print(f"{'Avg Waiting Time (sec)':<26} | {avg_fw:<13.2f} | {avg_qw:<6.2f} ({ql_w_imp:+.1f}%) | {avg_dw:<6.2f} ({dqn_w_imp:+.1f}%)")
    print(f"{'Total Vehicles Cleared':<26} | {fixed_cleared:<13d} | {ql_cleared:<15d} | {dqn_cleared:<15d}")
    print("=" * 75)

    problem_decision = evaluate_problem_statement_scenario(dqn)
    special_modes = evaluate_special_modes(dqn)

    summary = {
        "fixed_time": {
            "avg_queue": round(avg_fq, 2),
            "avg_wait_sec": round(avg_fw, 2),
            "total_cleared": fixed_cleared
        },
        "q_learning": {
            "avg_queue": round(avg_qq, 2),
            "avg_wait_sec": round(avg_qw, 2),
            "total_cleared": ql_cleared,
            "queue_reduction_pct": round(ql_q_imp, 1),
            "wait_reduction_pct": round(ql_w_imp, 1)
        },
        "dqn": {
            "avg_queue": round(avg_dq, 2),
            "avg_wait_sec": round(avg_dw, 2),
            "total_cleared": dqn_cleared,
            "queue_reduction_pct": round(dqn_q_imp, 1),
            "wait_reduction_pct": round(dqn_w_imp, 1)
        },
        "problem_statement_verification": problem_decision,
        "special_modes_verification": special_modes
    }

    with open("results/benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved evaluation comparison CSV -> {csv_out}")
    print("Saved benchmark summary JSON    -> results/benchmark_summary.json")
    return summary


if __name__ == "__main__":
    run_benchmark_comparison(steps=50)
