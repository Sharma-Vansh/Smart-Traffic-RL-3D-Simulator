"""
Master Training Pipeline for 4-Direction Smart Traffic Management System
Trains both Deep Q-Network (DQN) and Tabular Q-Learning agents on 4-way
traffic scenarios (Directions A, B, C, D + Ambulance Priority + Night Blinker Mode).
"""

import argparse
import csv
import os
import time

from src.traffic_env import TrafficJunctionEnv
from src.dqn_agent import DQNAgent
from src.q_learning_agent import QLearningAgent


def train_single_algorithm(algo="dqn", num_episodes=60, max_steps=50):
    os.makedirs("results", exist_ok=True)
    env = TrafficJunctionEnv(max_steps=max_steps, seed=42)

    if algo.lower() == "dqn":
        agent = DQNAgent(state_dim=13, action_dim=5)
        title = "Deep Q-Network (DQN)"
    else:
        agent = QLearningAgent(num_actions=5)
        title = "Tabular Q-Learning"

    print("=" * 72)
    print(f"TRAINING SMART TRAFFIC RL MODEL: {title}")
    print(f"Directions: A, B, C, D + Blinker | Episodes: {num_episodes} | Steps/Ep: {max_steps}")
    print("=" * 72)

    metrics = []
    start_t = time.time()

    for ep in range(1, num_episodes + 1):
        # Periodically include exact Problem Statement, Night Blinker & Ambulance scenarios
        if ep % 7 == 0:
            state, _ = env.reset(preset="problem_statement")
        elif ep % 9 == 0:
            state, _ = env.reset(preset="night_blinker")
        elif ep % 11 == 0:
            state, _ = env.reset(preset="ambulance_emergency")
        else:
            state, _ = env.reset()

        ep_reward = 0.0
        ep_losses = []
        ep_queues = []
        ep_waits = []
        ep_cleared = 0
        done = False

        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if algo.lower() == "dqn":
                loss = agent.step(state, action, reward, next_state, done)
            else:
                loss = agent.update(state, action, reward, next_state, done)

            if loss > 0:
                ep_losses.append(loss)

            ep_reward += reward
            ep_queues.append(info["total_queue"])
            ep_waits.append(info["avg_waiting_time"])
            ep_cleared += info["vehicles_cleared"]
            state = next_state

        agent.decay_epsilon()

        avg_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0
        avg_queue = sum(ep_queues) / len(ep_queues) if ep_queues else 0.0
        avg_wait = sum(ep_waits) / len(ep_waits) if ep_waits else 0.0

        row = {
            "episode": ep,
            "total_reward": round(ep_reward, 2),
            "avg_loss": round(avg_loss, 4),
            "avg_queue": round(avg_queue, 2),
            "avg_waiting_time": round(avg_wait, 2),
            "vehicles_cleared": ep_cleared,
            "epsilon": round(agent.epsilon, 4)
        }
        metrics.append(row)

        if ep == 1 or ep % 10 == 0 or ep == num_episodes:
            print(
                f"Ep {ep:02d}/{num_episodes:02d} | "
                f"Reward: {ep_reward:8.1f} | "
                f"Avg Queue: {avg_queue:5.1f} cars | "
                f"Avg Wait: {avg_wait:5.1f}s | "
                f"Cleared: {ep_cleared:4d} | "
                f"eps: {agent.epsilon:.3f}"
            )

    if algo.lower() == "dqn":
        model_path = "results/dqn_model.json"
        agent.save(model_path)
    else:
        model_path = "results/q_table.json"
        agent.save(model_path)

    csv_path = f"results/{algo.lower()}_training_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    elapsed = time.time() - start_t
    print("-" * 72)
    print(f"Saved trained model -> {model_path}")
    print(f"Saved training logs -> {csv_path} ({elapsed:.2f}s)\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Smart Traffic RL Models")
    parser.add_argument("--algo", type=str, default="both", choices=["dqn", "qlearning", "both"])
    parser.add_argument("--episodes", type=int, default=60)
    args = parser.parse_args()

    if args.algo in ("dqn", "both"):
        train_single_algorithm("dqn", num_episodes=args.episodes)
    if args.algo in ("qlearning", "both"):
        train_single_algorithm("qlearning", num_episodes=args.episodes)
