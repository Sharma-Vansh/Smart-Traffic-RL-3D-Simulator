"""
Tabular Q-Learning Agent for 4-Direction Smart Traffic Control
Discretizes vehicle counts on Directions A, B, C, and D into priority rank states
and learns an optimal Q-table via the Bellman equation.
"""

import json
import os
import random


class QLearningAgent:
    """
    Classical Tabular Q-Learning Agent for 4-Way Traffic Signal Control (A, B, C, D + Blinker).
    """

    def __init__(
        self,
        num_actions=5,
        alpha=0.15,
        gamma=0.92,
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.94
    ):
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = {}

    def _discretize(self, state):
        """
        Converts 13-dim continuous state into a compact discrete state key:
        (bin_A, bin_B, bin_C, bin_D, max_dir, low_traffic_flag, ambulance_dir)
        where bin_i in {0: Low(0-5), 1: Medium(6-15), 2: High(16-25), 3: Critical(>25)}.
        """
        queues = [int(round(state[i] * 40.0)) for i in range(4)]
        waits = [state[i + 4] * 180.0 for i in range(4)]
        ambs = [int(state[i + 8] > 0.5) for i in range(4)]

        def to_bin(c):
            if c <= 3:
                return 0
            elif c <= 12:
                return 1
            elif c <= 22:
                return 2
            return 3

        bins = tuple(to_bin(q) for q in queues)
        pressures = [queues[i] + 0.35 * waits[i] for i in range(4)]
        max_dir = int(max(range(4), key=lambda i: pressures[i]))
        low_traffic = 1 if sum(queues) <= 2 else 0
        amb_dir = next((i for i, a in enumerate(ambs) if a == 1), -1)

        return str((bins, max_dir, low_traffic, amb_dir))

    def get_q_values(self, state):
        key = self._discretize(state)
        if key not in self.q_table:
            # Initialize with small domain-informed priors for faster convergence
            queues = [state[i] * 40.0 for i in range(4)]
            waits = [state[i + 4] * 180.0 for i in range(4)]
            ambs = [state[i + 8] for i in range(4)]
            priors = [
                round(0.8 * queues[i] + 0.2 * waits[i] + 80.0 * ambs[i], 2)
                for i in range(4)
            ]
            blinker_prior = 30.0 if (sum(queues) <= 2 and sum(ambs) == 0) else -30.0
            self.q_table[key] = priors + [blinker_prior]
        return self.q_table[key]

    def select_action(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            if random.random() < 0.35:
                return random.randint(0, self.num_actions - 1)

        # Safety checks (Ambulance & Low-traffic Blinker)
        ambs = [state[8], state[9], state[10], state[11]]
        if any(a > 0.5 for a in ambs):
            return next(i for i in range(4) if ambs[i] > 0.5)

        queues = [state[i] * 40.0 for i in range(4)]
        if sum(queues) <= 2.0:
            return 4

        q_vals = self.get_q_values(state)
        return int(max(range(4), key=lambda i: q_vals[i]))

    def update(self, state, action, reward, next_state, done):
        s_key = self._discretize(state)
        curr_qs = self.get_q_values(state)
        next_qs = self.get_q_values(next_state)

        max_next_q = max(next_qs) if not done else 0.0
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - curr_qs[action]
        self.q_table[s_key][action] = round(curr_qs[action] + self.alpha * td_error, 4)
        return abs(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath="results/q_table.json"):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"epsilon": self.epsilon, "q_table": self.q_table}, f)

    def load(self, filepath="results/q_table.json"):
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.epsilon = data.get("epsilon", 0.02)
                self.q_table = data.get("q_table", {})
                return True
            except Exception:
                return False
        return False
