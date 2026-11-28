"""
Smart Traffic Management System - 3D Web Simulator & RL Backend Server
Serves the Three.js 3D Intersection Dashboard and exposes REST API endpoints
for live RL signal control, 4-camera CCTV vehicle counting, ambulance priority,
and night blinker mode.
Uses Python's built-in http.server so it runs with zero external dependencies.
"""

import argparse
import base64
import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from src.traffic_env import DIRECTIONS, TrafficJunctionEnv, compute_dynamic_green_time
from src.dqn_agent import DQNAgent
from src.q_learning_agent import QLearningAgent
from src.baseline import FixedTimeController
from src.vision_counter import TrafficVisionCounter


class TrafficAppController:
    """Holds live simulation state, trained RL models, and 4-camera vision counter."""

    def __init__(self):
        self.env = TrafficJunctionEnv(max_steps=500, seed=42)
        self.dqn = DQNAgent(state_dim=13, action_dim=5)
        self.dqn.load("results/dqn_model.json")

        self.qlearn = QLearningAgent(num_actions=5)
        self.qlearn.load("results/q_table.json")

        self.fixed = FixedTimeController(fixed_green_sec=30)
        self.vision = TrafficVisionCounter()

        self.control_mode = "dqn"  # 'dqn', 'qlearning', 'fixed', or 'blinker'
        self.state, self.last_info = self.env.reset(preset="problem_statement")
        self.history = []
        self.benchmark_summary = self._load_benchmark()

    def _load_benchmark(self):
        path = "results/benchmark_summary.json"
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def get_full_payload(self):
        self.state = self.env.get_state()
        decision = self.dqn.explain_decision(self.state)

        if self.control_mode == "blinker":
            active_phase = 4
        else:
            active_phase = self.env.current_phase

        cameras = self.vision.generate_cctv_detections(
            queues=self.env.queues,
            ambulances=self.env.ambulances,
            active_phase=active_phase
        )

        return {
            "control_mode": self.control_mode,
            "step": self.env.step_count,
            "sim_time_sec": self.env.sim_time_sec,
            "queues": dict(zip(DIRECTIONS, self.env.queues)),
            "wait_times": {DIRECTIONS[i]: round(self.env.wait_times[i], 1) for i in range(4)},
            "ambulances": {DIRECTIONS[i]: bool(self.env.ambulances[i]) for i in range(4)},
            "active_phase": active_phase,
            "active_direction": DIRECTIONS[active_phase] if active_phase < 4 else "BLINKER",
            "rl_decision": decision,
            "cameras": cameras,
            "last_info": self.last_info,
            "history": self.history[-25:],
            "benchmark": self.benchmark_summary
        }

    def step_simulation(self):
        self.state = self.env.get_state()
        if self.control_mode == "fixed":
            action = self.fixed.select_action(self.state)
            self.state, reward, _, _, self.last_info = self.env.step(action, fixed_green_duration=30)
        elif self.control_mode == "qlearning":
            action = self.qlearn.select_action(self.state, explore=False)
            self.state, reward, _, _, self.last_info = self.env.step(action)
        elif self.control_mode == "blinker":
            action = 4
            self.state, reward, _, _, self.last_info = self.env.step(action)
        else:
            action = self.dqn.select_action(self.state, explore=False)
            self.state, reward, _, _, self.last_info = self.env.step(action)

        self.history.append({
            "step": self.env.step_count,
            "action": action,
            "direction": DIRECTIONS[action] if action < 4 else "BLINKER",
            "green_duration": self.last_info["green_duration"],
            "total_queue": self.last_info["total_queue"],
            "avg_wait": self.last_info["avg_waiting_time"],
            "cleared": self.last_info["vehicles_cleared"],
            "reward": round(reward, 2),
            "reason": self.last_info["reason"]
        })
        return self.get_full_payload()

    def apply_preset(self, preset_name):
        self.fixed.reset()
        self.state, self.last_info = self.env.reset(preset=preset_name)
        if preset_name == "night_blinker":
            self.control_mode = "dqn"
            self.env.current_phase = 4
        else:
            # Immediately align current phase with RL's top priority for clean visual start
            top_act = self.dqn.select_action(self.state, explore=False)
            self.env.current_phase = top_act
        return self.get_full_payload()

    def set_manual_counts(self, counts_dict, ambulances_dict=None, control_mode=None):
        if control_mode:
            self.control_mode = control_mode
        for i, d_name in enumerate(DIRECTIONS):
            if d_name in counts_dict:
                self.env.queues[i] = max(0, min(40, int(counts_dict[d_name])))
                if self.env.queues[i] > 0 and self.env.wait_times[i] == 0:
                    self.env.wait_times[i] = 15.0
            if ambulances_dict and d_name in ambulances_dict:
                self.env.ambulances[i] = 1 if ambulances_dict[d_name] else 0
                if self.env.ambulances[i] == 1 and self.env.queues[i] == 0:
                    self.env.queues[i] = 5

        self.state = self.env.get_state()
        if self.control_mode in ("dqn", "qlearning"):
            self.env.current_phase = self.dqn.select_action(self.state, explore=False)
        elif self.control_mode == "blinker":
            self.env.current_phase = 4

        return self.get_full_payload()


CONTROLLER = TrafficAppController()
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class TrafficHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # Keep console clean

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/state":
            return self._send_json(CONTROLLER.get_full_payload())

        # Serve static files
        if path == "/" or path == "":
            file_path = os.path.join(STATIC_DIR, "index.html")
        elif path.startswith("/results/"):
            rel = path.lstrip("/")
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)
        else:
            rel = path.lstrip("/")
            file_path = os.path.join(STATIC_DIR, rel)

        if os.path.exists(file_path) and os.path.isfile(file_path):
            mime, _ = mimetypes.guess_type(file_path)
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", mime or "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            payload = {}

        if parsed.path == "/api/step":
            return self._send_json(CONTROLLER.step_simulation())

        if parsed.path == "/api/preset":
            preset = payload.get("preset", "problem_statement")
            return self._send_json(CONTROLLER.apply_preset(preset))

        if parsed.path == "/api/update_counts":
            counts = payload.get("queues", {})
            ambs = payload.get("ambulances", {})
            mode = payload.get("control_mode", None)
            return self._send_json(CONTROLLER.set_manual_counts(counts, ambs, mode))

        if parsed.path == "/api/vision_analyze":
            direction = payload.get("direction", "A")
            filename = payload.get("filename", f"CAM_{direction}_frame.jpg")
            preset_hint = payload.get("preset_hint", None)
            b64_data = payload.get("image_base64", "")
            raw_bytes = b""
            if b64_data:
                try:
                    raw_bytes = base64.b64decode(b64_data.split(",")[-1])
                except Exception:
                    raw_bytes = b""
            vision_res = CONTROLLER.vision.analyze_uploaded_frame(
                filename=filename,
                raw_bytes=raw_bytes,
                target_direction=direction,
                preset_hint=preset_hint
            )
            # Automatically feed detected count & ambulance into RL state!
            CONTROLLER.set_manual_counts(
                {direction: vision_res["vehicle_count"]},
                {direction: vision_res["ambulance_detected"]}
            )
            return self._send_json({
                "vision_result": vision_res,
                "state": CONTROLLER.get_full_payload()
            })

        return self._send_json({"error": "Unknown endpoint"}, status=404)


def run_server(port=8000):
    server = ThreadingHTTPServer(("127.0.0.1", port), TrafficHTTPHandler)
    print("=" * 72)
    print("3D SMART TRAFFIC RL SIMULATOR & CAMERA VISION SERVER RUNNING")
    print(f"Open in Browser: http://localhost:{port}")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    run_server(port=args.port)
