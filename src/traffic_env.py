"""
4-Direction Smart Traffic Junction Reinforcement Learning Environment
Models Directions A (North), B (East), C (South), and D (West),
Dynamic Green Time Allocation, Ambulance Priority, and Night Yellow Blinker Mode.
"""

import math
import random

DIRECTIONS = ["A", "B", "C", "D"]
ACTION_NAMES = {
    0: "Direction A Green",
    1: "Direction B Green",
    2: "Direction C Green",
    3: "Direction D Green",
    4: "Yellow Blinker Mode (Low Traffic / Night)"
}


def compute_dynamic_green_time(vehicle_count, min_green=10, max_green=35):
    """
    Calculates dynamic green light duration (in seconds) based on camera vehicle count.
    Example from Problem Statement:
      - Line A (30 vehicles) -> min(35, 10 + 0.8 * 30) = 34 sec
      - Line C (20 vehicles) -> 10 + 0.8 * 20 = 26 sec
      - Line B (10 vehicles) -> 10 + 0.8 * 10 = 18 sec
      - Line D ( 5 vehicles) -> 10 + 0.8 *  5 = 14 sec
    """
    if vehicle_count <= 0:
        return min_green
    raw = int(round(min_green + 0.8 * vehicle_count))
    return max(min_green, min(max_green, raw))


class TrafficJunctionEnv:
    """
    Reinforcement Learning Environment for a 4-Way Junction with Directions A, B, C, and D.

    State Vector (13 dimensions, normalized to [0, 1]):
      [0..3]  : Normalized vehicle counts [q_A, q_B, q_C, q_D] / 40.0
      [4..7]  : Normalized waiting time [w_A, w_B, w_C, w_D] / 180.0
      [8..11] : Ambulance presence flags [amb_A, amb_B, amb_C, amb_D] in {0.0, 1.0}
      [12]    : Current active phase / 4.0 (0=A, 1=B, 2=C, 3=D, 4=Blinker)

    Action Space (Discrete 5):
      0 -> Direction A Green
      1 -> Direction B Green
      2 -> Direction C Green
      3 -> Direction D Green
      4 -> Yellow Blinker Mode (Night / Low-Traffic)
    """

    def __init__(self, max_steps=60, seed=None):
        self.state_dim = 13
        self.action_dim = 5
        self.max_steps = max_steps
        self.max_capacity = 40.0
        self.max_wait_norm = 180.0
        self.yellow_duration = 3
        self.discharge_rate = 1.15  # Vehicles cleared per second of green light

        if seed is not None:
            random.seed(seed)

        self.queues = [30, 10, 20, 5]          # [A, B, C, D]
        self.wait_times = [0.0, 0.0, 0.0, 0.0] # Average waiting time per vehicle on [A, B, C, D]
        self.ambulances = [0, 0, 0, 0]         # 1 if ambulance present on [A, B, C, D]
        self.current_phase = 0                 # 0=A, 1=B, 2=C, 3=D, 4=Blinker
        self.step_count = 0
        self.sim_time_sec = 0
        self.scenario_mode = "standard"
        self.arrival_rates = [0.32, 0.14, 0.24, 0.08]  # Asymmetric traffic like A>C>B>D

    def reset(self, preset=None):
        """
        Resets the junction environment.
        Supported presets:
          - 'problem_statement': Starts with exact [A=30, B=10, C=20, D=5] from user's problem statement
          - 'night_blinker': Very low traffic [0..2] vehicles to test Yellow Blinker Mode
          - 'ambulance_emergency': Spawns an ambulance on a congested direction
          - None / 'random': Random realistic traffic distribution for RL training
        """
        self.step_count = 0
        self.sim_time_sec = 0
        self.wait_times = [15.0, 10.0, 12.0, 8.0]
        self.ambulances = [0, 0, 0, 0]
        self.current_phase = 0

        if preset == "problem_statement":
            self.scenario_mode = "problem_statement"
            self.queues = [30, 10, 20, 5]
            self.wait_times = [30.0, 20.0, 25.0, 15.0]
            self.arrival_rates = [0.28, 0.12, 0.20, 0.07]
        elif preset == "night_blinker":
            self.scenario_mode = "night_blinker"
            self.queues = [1, 0, 1, 0]
            self.wait_times = [3.0, 0.0, 2.0, 0.0]
            self.arrival_rates = [0.02, 0.01, 0.02, 0.01]
        elif preset == "ambulance_emergency":
            self.scenario_mode = "ambulance_emergency"
            self.queues = [28, 14, 22, 8]
            self.ambulances = [0, 1, 0, 0]  # Ambulance waiting on Direction B
            self.arrival_rates = [0.25, 0.15, 0.20, 0.08]
        else:
            # Diverse training scenarios: 75% busy asymmetric, 15% night low-traffic, 10% ambulance
            roll = random.random()
            if roll < 0.15:
                self.scenario_mode = "night_blinker"
                self.queues = [random.randint(0, 1) for _ in range(4)]
                self.wait_times = [float(q * 3) for q in self.queues]
                self.arrival_rates = [0.02, 0.01, 0.02, 0.01]
            else:
                self.scenario_mode = "standard"
                # Randomize heavy & light directions so agent learns general priority
                base = [random.randint(18, 35), random.randint(8, 16), random.randint(15, 26), random.randint(3, 10)]
                random.shuffle(base)
                self.queues = base
                self.wait_times = [float(random.randint(10, 35)) if q > 0 else 0.0 for q in self.queues]
                self.arrival_rates = [max(0.05, q / 110.0) for q in self.queues]
                if roll > 0.88:
                    amb_dir = random.randint(0, 3)
                    self.ambulances[amb_dir] = 1
                    self.queues[amb_dir] = max(self.queues[amb_dir], 6)

        return self.get_state(), self._get_info(0, 30, "Reset")

    def get_state(self):
        """Returns the 13-dimensional normalized state vector."""
        norm_q = [min(q / self.max_capacity, 1.0) for q in self.queues]
        norm_w = [min(w / self.max_wait_norm, 1.0) for w in self.wait_times]
        amb = [float(a) for a in self.ambulances]
        phase_norm = [float(self.current_phase) / 4.0]
        return norm_q + norm_w + amb + phase_norm

    def step(self, action, fixed_green_duration=None):
        """
        Executes one signal phase decision.
        If fixed_green_duration is provided (e.g., 30s for Fixed-Time baseline),
        uses that duration; otherwise uses RL dynamic green duration based on vehicle count.
        """
        self.step_count += 1
        prev_queues = list(self.queues)
        total_vehicles_before = sum(prev_queues)

        # Check highest pressure direction before action (count + 0.35 * wait_time)
        pressures = [self.queues[i] + 0.35 * self.wait_times[i] for i in range(4)]
        best_dir = int(max(range(4), key=lambda i: pressures[i]))
        max_queue_dir = int(max(range(4), key=lambda i: self.queues[i]))
        has_ambulance = any(self.ambulances)
        amb_dirs = [i for i, a in enumerate(self.ambulances) if a == 1]

        vehicles_cleared = 0
        amber_delay = 0
        reason = ""

        if action == 4:
            # YELLOW BLINKER MODE (Night / Low-Traffic Mode)
            green_duration = 10
            self.current_phase = 4
            if total_vehicles_before <= 4 and not has_ambulance:
                # Ideal low-traffic blinker operation: all cars trickle through smoothly
                for i in range(4):
                    cleared_i = min(self.queues[i], 2)
                    self.queues[i] -= cleared_i
                    vehicles_cleared += cleared_i
                    self.wait_times[i] = max(0.0, self.wait_times[i] * 0.3)
                reason = "Night/Low-Traffic Yellow Blinker Mode Active"
            else:
                # Unsafe/inefficient blinker use during heavy traffic!
                for i in range(4):
                    self.wait_times[i] += green_duration * 1.5
                reason = "Improper Blinker Mode in Heavy Traffic"
        else:
            # Standard Direction Green Action (0=A, 1=B, 2=C, 3=D)
            chosen_dir = int(action)
            if chosen_dir != self.current_phase:
                amber_delay = self.yellow_duration

            if fixed_green_duration is not None:
                green_duration = int(fixed_green_duration)
            else:
                green_duration = compute_dynamic_green_time(self.queues[chosen_dir])

            self.current_phase = chosen_dir

            # Clear vehicles on the green direction
            capacity_to_clear = int(round(green_duration * self.discharge_rate))
            vehicles_cleared = min(self.queues[chosen_dir], capacity_to_clear)
            self.queues[chosen_dir] -= vehicles_cleared

            # Update waiting time on the serviced direction
            if self.queues[chosen_dir] == 0:
                self.wait_times[chosen_dir] = 0.0
            else:
                self.wait_times[chosen_dir] = max(2.0, self.wait_times[chosen_dir] * 0.25)

            # Clear ambulance if present on the serviced direction
            if self.ambulances[chosen_dir] == 1:
                self.ambulances[chosen_dir] = 0
                reason = f"EMERGENCY OVERRIDE: Ambulance cleared on Direction {DIRECTIONS[chosen_dir]}"
            else:
                reason = f"Direction {DIRECTIONS[chosen_dir]} Green ({green_duration}s) based on {prev_queues[chosen_dir]} waiting vehicles"

            # Other 3 directions accumulate waiting time while Red
            elapsed_phase_time = green_duration + amber_delay
            for i in range(4):
                if i != chosen_dir and self.queues[i] > 0:
                    self.wait_times[i] += elapsed_phase_time

        # Simulate new vehicle arrivals across all 4 directions during the phase
        elapsed_total = green_duration + amber_delay
        self.sim_time_sec += elapsed_total
        for i in range(4):
            expected_arrivals = self.arrival_rates[i] * (elapsed_total / 3.2)
            noise = random.uniform(-0.35, 0.45)
            new_cars = max(0, int(round(expected_arrivals + noise)))
            if self.queues[i] == 0 and new_cars > 0:
                self.wait_times[i] = 4.0
            self.queues[i] = min(int(self.max_capacity), self.queues[i] + new_cars)

        # Occasional random ambulance arrival during standard training/eval
        if self.scenario_mode == "standard" and not any(self.ambulances) and random.random() < 0.06:
            r_dir = random.randint(0, 3)
            self.ambulances[r_dir] = 1
            self.queues[r_dir] = max(self.queues[r_dir], 4)

        # Compute Reward
        reward = self._compute_reward(
            action=action,
            prev_queues=prev_queues,
            vehicles_cleared=vehicles_cleared,
            best_dir=best_dir,
            max_queue_dir=max_queue_dir,
            amb_dirs=amb_dirs,
            total_vehicles_before=total_vehicles_before
        )

        terminated = self.step_count >= self.max_steps
        truncated = False
        info = self._get_info(vehicles_cleared, green_duration, reason)

        return self.get_state(), reward, terminated, truncated, info

    def _compute_reward(
        self,
        action,
        prev_queues,
        vehicles_cleared,
        best_dir,
        max_queue_dir,
        amb_dirs,
        total_vehicles_before
    ):
        """
        Composite RL Reward Function:
        1. Positive throughput reward for vehicles cleared
        2. Priority bonus for selecting the highest vehicle count / highest pressure road
        3. Emergency ambulance bonus (+60) or penalty (-100) if ignored
        4. Blinker mode bonus (+30) during low traffic (<= 3 cars), penalty (-80) during heavy traffic
        5. Negative congestion penalty proportional to remaining queues and waiting times
        """
        total_queue_after = sum(self.queues)
        # Weighted vehicle waiting delay across all 4 roads
        total_vehicle_wait = sum(self.queues[i] * self.wait_times[i] for i in range(4)) / 10.0

        reward = (2.2 * vehicles_cleared) - (0.55 * total_queue_after) - (0.20 * total_vehicle_wait)

        # 1. Ambulance priority check
        if amb_dirs:
            if action in amb_dirs:
                reward += 65.0
            else:
                reward -= 100.0

        # 2. Blinker mode check
        if action == 4:
            if total_vehicles_before <= 3 and not amb_dirs:
                reward += 35.0
            else:
                reward -= 85.0
        else:
            # If traffic was almost empty and agent failed to use Blinker mode
            if total_vehicles_before <= 2 and not amb_dirs:
                reward -= 20.0
            # Priority bonus for picking the direction with highest queue or pressure
            if action == best_dir or action == max_queue_dir:
                reward += 18.0
            elif prev_queues[action] == 0 and total_vehicles_before > 0:
                # Penalty for giving green light to a completely empty road while others wait
                reward -= 45.0

        return float(reward)

    def _get_info(self, vehicles_cleared, green_duration, reason):
        total_q = sum(self.queues)
        avg_wait = (
            sum(self.queues[i] * self.wait_times[i] for i in range(4)) / max(1, total_q)
            if total_q > 0 else 0.0
        )
        return {
            "step": self.step_count,
            "sim_time_sec": self.sim_time_sec,
            "queues": dict(zip(DIRECTIONS, self.queues)),
            "wait_times": {DIRECTIONS[i]: round(self.wait_times[i], 1) for i in range(4)},
            "ambulances": dict(zip(DIRECTIONS, self.ambulances)),
            "active_phase": self.current_phase,
            "active_phase_name": ACTION_NAMES.get(self.current_phase, "Unknown"),
            "green_duration": green_duration,
            "vehicles_cleared": vehicles_cleared,
            "total_queue": total_q,
            "avg_waiting_time": round(avg_wait, 2),
            "reason": reason
        }
