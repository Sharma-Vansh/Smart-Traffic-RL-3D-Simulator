# 🚦 Smart-Traffic-RL-3D-Simulator
### Reinforcement Learning (DQN & Tabular Q-Learning) • Live Computer Vision (YOLOv8 / COCO-SSD) • 108 Ambulance Priority • Night Blinker Mode • 3D Indian Junction Digital Twin

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Deep RL](https://img.shields.io/badge/Reinforcement_Learning-DQN_%26_Q--Learning-10b981)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-YOLOv8_%7C_OpenCV_%7C_COCO--SSD-38bdf8)
![3D Engine](https://img.shields.io/badge/3D_Simulation-Three.js_WebGL-f59e0b?logo=threedotjs&logoColor=white)
![Institution](https://img.shields.io/badge/Institution-ITM_University_Gwalior-ef4444)

An end-to-end **AI & Reinforcement Learning-Based Smart Traffic Management System** designed for a 4-way urban intersection (**Directions A, B, C, and D**). The system replaces rigid 30-second fixed timers with real-time camera vehicle counting, **Deep Q-Network (DQN)** dynamic signal scheduling, **108 Emergency Ambulance Preemption**, **Automatic Night Yellow-Blinker Mode**, and an interactive **3D Indian Road Junction Simulator** built with Three.js.

---

## 📌 1. Problem Statement & Proposed Solution

At present, traditional road junctions with four directions (**A, B, C, and D**) operate on a **fixed timer** set equally for every direction (e.g., `A = 30 sec, B = 30 sec, C = 30 sec, D = 30 sec`), or switch manually to a yellow blinker mode at night.

| Direction | Present Fixed Timer | Vehicles Waiting (Example) | RL Smart Priority Order | RL Dynamic Green Timer | RL Q-Value |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Direction A (North)** | 30 sec | **30 vehicles** | **#1 (1st Green)** | **34 sec** | `120.01` |
| **Direction B (East)** | 30 sec | **10 vehicles** | **#3 (3rd Green)** | **18 sec** | `65.55` |
| **Direction C (South)** | 30 sec | **20 vehicles** | **#2 (2nd Green)** | **26 sec** | `89.24` |
| **Direction D (West)** | 30 sec | **5 vehicles** | **#4 (4th Green)** | **14 sec** | `48.06` |

### Core Limitations of Present Fixed-Time Signals:
1. **Equal Green Time to Unequal Traffic:** Direction D with only 5 vehicles wastes 30 seconds of green light while 30 vehicles on Direction A and 20 vehicles on Direction C sit idling.
2. **Delayed Emergency Response:** An emergency **108 Ambulance** approaching on any lane is forced to wait behind red signals until the fixed rotation reaches its lane.
3. **Rigid Low-Traffic Operation:** Fixed timers do not dynamically transition into and out of **Yellow Blinker Mode** based on real-time camera counts.

### Our AI Solution:
- **Live Camera Vehicle Counting:** Signal-mounted CCTV feeds (`CAM-A, CAM-B, CAM-C, CAM-D`) capture live video frames and count waiting vehicles on each approach road.
- **Reinforcement Learning Signal Optimization:** Our **Deep Q-Network (DQN)** and **Tabular Q-Learning** agents observe vehicle counts and waiting delays across all 4 approaches, grant priority to high-density roads, and allocate a **Dynamic Green Duration** ($10\text{s} - 35\text{s}$).
- **🚨 108 Emergency Ambulance Preemption:** Whenever our hybrid **YOLOv8 / COCO-SSD + RGB Pixel Signature Classifier** identifies a **108 Emergency Ambulance** on any line (`A, B, C, or D`), the controller immediately preempts normal scheduling and opens a **Green Corridor**.
- **🌙 Automatic Night Yellow-Blinker Mode:** When total waiting vehicles across all 4 directions drop to $\le 2$ (night / ultra-low traffic), all four traffic lights automatically switch to **Yellow Blinker Mode**.
- **🎮 3D Indian Junction Digital Twin:** Visualized in a full-screen 3D WebGL environment featuring authentic 3D lofted Indian vehicles (**Mahindra Scorpio-N**, **Maruti Suzuki Swift**, **Tata Nexon.ev**, **Tata Marcopolo DTC City Bus**, **Bajaj RE Auto-Rickshaw**, and **108 Force Traveller Ambulance**).

---

## 📊 2. Visual Performance & Benchmark Charts

### A. Problem Statement Verification (`A=30, B=10, C=20, D=5`)
![Problem Statement Priority Chart](results/problem_statement_priority_chart.svg)

### B. Average Vehicle Waiting Time Comparison (`-51.8% Delay Reduction`)
![Waiting Time Comparison](results/waiting_time_comparison.svg)

### C. Total Waiting Queue Length Comparison (`-45.8% Queue Reduction`)
![Queue Length Comparison](results/queue_length_comparison.svg)

### D. Deep Q-Network (DQN) 60-Episode Training Convergence
![DQN Training Reward Curve](results/dqn_training_reward_curve.svg)

---

## 🔄 3. System Architecture & Workflow Pipeline

```text
+-----------------------------------------------------------------------------------+
| 1. LIVE CCTV CAMERA FEEDS (CAM-A, CAM-B, CAM-C, CAM-D)                            |
|    - Public Highway/Intersection Live Streams (.mp4 / Caltrans DOT .m3u8 HLS)     |
|    - Live WebRTC Laptop/Mobile Webcam & Custom Photo/Video Frame Upload           |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| 2. COMPUTER VISION & DEEP LEARNING DETECTOR (src/vision_counter.py & app3d.js)    |
|    - Ultralytics YOLOv8 / TensorFlow.js COCO-SSD detects vehicles per lane        |
|    - RGB Pixel Signature Classifier detects 108 Emergency Ambulance (White+Red)   |
|    - Outputs: Queues [q_A, q_B, q_C, q_D] & Ambulance Flags [amb_A..amb_D]        |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| 3. REINFORCEMENT LEARNING CONTROLLER (src/dqn_agent.py & src/q_learning_agent.py) |
|    - 13-D State Vector: S_t = [q_A..D, w_A..D, amb_A..D, active_phase]            |
|    - Safety Layer 1: If 108 Ambulance present -> Immediate Green Override!        |
|    - Safety Layer 2: If total vehicles <= 2   -> All-4 Yellow Blinker Mode!       |
|    - RL Policy: DQN (13 -> 48 -> 48 -> 5) selects optimal direction & duration:   |
|      T_green(d) = clip(10 + 0.8 * q_d, 10 sec, 35 sec)                            |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| 4. 3D INDIAN JUNCTION SIMULATOR (Three.js WebGL — static/index.html & app3d.js)   |
|    - 3D Sculpted Fleet: Scorpio-N, Swift, Nexon.ev, DTC Bus, Auto & 108 Ambulance |
|    - Overhead Signal Gantries, 3D AI Target-Lock Scanner Box & Expandable CCTV UI |
+-----------------------------------------------------------------------------------+
```

---

## 🛠️ 4. Technical Stack & AI/ML/DL Architecture Split

| Component Layer | Portion (%) | Technologies & Frameworks Used | Role in Project |
| :--- | :---: | :--- | :--- |
| **Deep Learning (DL) & Deep RL** | **45%** | **PyTorch (`torch.nn`)**, **3-Layer MLP (`DQNAgent`)**, **Ultralytics YOLOv8**, **TensorFlow.js (`COCO-SSD`)** | Approximates action-value function $Q(s, a; \theta)$ with Experience Replay & Target Network; performs real-time neural object detection on camera frames. |
| **Machine Learning (ML) & Classical RL** | **30%** | **Tabular Q-Learning**, **Custom Gymnasium MDP (`TrafficJunctionEnv`)**, **RGB Pixel Classifier** | Discretizes queue density into priority bins, applies Bellman tabular updates, computes multi-objective rewards, and classifies ambulance color signatures. |
| **3D Digital Twin & Web Engineering** | **25%** | **Three.js (`r128` WebGL)**, **JavaScript ES6**, **HLS.js**, **WebRTC**, **Python `ThreadingHTTPServer`** | Renders 60 FPS 3D lofted Indian vehicles, dynamic weather (`Day/Sunset/Night/Rain`), expandable 4-camera CCTV control dock, and REST API endpoints. |

---

## 📂 5. Project Directory & Detailed File-by-File Guide

```text
Smart-Traffic-RL-3D-Simulator/
│
├── README.md                                  # Master GitHub documentation (This file)
├── PRD.md                                     # Product Requirement Document & mathematical specs
├── VIVA_GUIDE.md                              # Simple Hinglish file-by-file & Viva preparation guide
├── requirements.txt                           # Python package dependencies
│
├── src/                                       # CORE AI, RL & COMPUTER VISION MODULES
│   ├── __init__.py                            # Package initializer
│   ├── traffic_env.py                         # 4-Direction (A, B, C, D) Markov Decision Process (MDP) Environment
│   ├── dqn_agent.py                           # Deep Q-Network (DQN) Agent, Replay Buffer & Safety Preemption Layer
│   ├── q_learning_agent.py                    # Classical Tabular Q-Learning Agent (Discrete Q-Table)
│   ├── baseline.py                            # Present System Fixed-Time Controller (30s per direction)
│   └── vision_counter.py                      # Live Stream & Camera Frame Vehicle/Ambulance Counter (YOLOv8/OpenCV)
│
├── train.py                                   # Training pipeline for DQN & Tabular Q-Learning (60 episodes)
├── evaluate.py                                # Evaluates [A=30,B=10,C=20,D=5], Ambulance, Blinker & 50-step Benchmark
├── plot_results.py                            # Generates publication-quality SVG/PNG charts in results/
├── app.py                                     # Python REST API & Web Server hosting the 3D Simulator
│
├── static/                                    # 3D INDIAN JUNCTION SIMULATOR & EXPANDABLE CCTV DASHBOARD
│   ├── index.html                             # Main 3D Viewport, GTA-Style HUD, Expandable 4-Camera Dock & Controls
│   ├── style.css                              # Responsive HUD overlays, 2x2 HD CCTV grid & animations
│   └── app3d.js                               # Three.js 3D Lofted Indian Vehicles, Pixel+COCO-SSD AI & Car Physics
│
├── data/                                      # DATASET & SAMPLE CAMERA FRAMES
│   ├── traffic_junction_dataset.csv           # 200 recorded 4-camera traffic frames & optimal RL signal decisions
│   └── sample_cctv_frames/                    # 5 sample CCTV frames for testing image upload & ambulance detection
│
└── results/                                   # TRAINED WEIGHTS, LOGS & BENCHMARK CHARTS
    ├── dqn_model.json                         # Trained Deep Q-Network weights
    ├── q_table.json                           # Trained Tabular Q-Learning lookup table
    ├── dqn_training_metrics.csv               # Episode-by-episode DQN training metrics
    ├── qlearning_training_metrics.csv         # Episode-by-episode Q-Learning training metrics
    ├── dqn_eval_comparison.csv                # Step-by-step evaluation comparison log
    ├── benchmark_summary.json                 # Summary JSON of all benchmark experiments
    └── *.svg                                  # Generated performance comparison graphs
```

### Detailed File Descriptions:

1. **[`src/traffic_env.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/src/traffic_env.py)**
   - Implements `TrafficJunctionEnv`, modeling the 4 approach roads (`A, B, C, D`).
   - **State Space ($\mathcal{S} \in \mathbb{R}^{13}$):** Normalized vehicle counts $[q_A, q_B, q_C, q_D]$, normalized waiting times $[w_A, w_B, w_C, w_D]$, binary ambulance flags $[\text{amb}_A, \text{amb}_B, \text{amb}_C, \text{amb}_D]$, and active signal phase.
   - **Action Space ($\mathcal{A} = \{0, 1, 2, 3, 4\}$):** `0..3` grant Green to Direction `A..D` with dynamic duration $T_{\text{green}}(d) = \text{clip}(10 + 0.8 \cdot q_d, 10\text{s}, 35\text{s})$; `4` activates **All-4 Yellow Blinker Mode**.
   - **Reward Function ($\mathcal{R}$):** Rewards vehicle throughput (`+2.2/car`), highest-pressure queue selection (`+18`), ambulance preemption (`+65`), and low-traffic blinker operation (`+35`), while penalizing queue accumulation, waiting delay, and red-light ambulance delays (`-100`).

2. **[`src/dqn_agent.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/src/dqn_agent.py)**
   - Implements `DQNAgent` using a **3-Layer Multi-Layer Perceptron (`13 -> 48 -> 48 -> 5`)** with ReLU activations, a `10,000`-capacity **Experience Replay Buffer**, and a periodic **Target Network** to stabilize Bellman MSE loss updates.
   - Includes a zero-dependency pure-Python neural network (`PureMLP`) synchronized with PyTorch (`TorchDQNNet`) so training and inference run seamlessly in any Python environment.
   - Provides `explain_decision(state)` to output full priority rankings, Q-values, and dynamic green timers for the 3D UI.

3. **[`src/q_learning_agent.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/src/q_learning_agent.py)**
   - Implements `QLearningAgent`, discretizing continuous vehicle counts into 4 congestion tiers (`Low: 0–3`, `Medium: 4–12`, `High: 13–22`, `Critical: >22`) and updating a tabular dictionary via the Bellman optimality equation.

4. **[`src/baseline.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/src/baseline.py)**
   - Implements `FixedTimeController(fixed_green_sec=30)`, simulating the present municipal traffic system (`A=30s -> B=30s -> C=30s -> D=30s`) for benchmark comparison.

5. **[`src/vision_counter.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/src/vision_counter.py)**
   - Implements `TrafficVisionCounter`, managing the catalog of live traffic streams (`LIVE_TRAFFIC_STREAMS`), OpenCV `VideoCapture` stream sampling, and **Ultralytics YOLOv8 (`yolov8n.pt`)** vehicle & emergency detection.

6. **[`train.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/train.py), [`evaluate.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/evaluate.py) & [`plot_results.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/plot_results.py)**
   - `train.py`: Trains both `DQN` and `Tabular Q-Learning` across 60 episodes (`3,000` steps) covering rush-hour, `[30, 10, 20, 5]`, night blinker, and ambulance emergency scenarios.
   - `evaluate.py`: Verifies the exact Problem Statement scenario, emergency preemption, and runs a 50-cycle head-to-head benchmark against the 30-second Fixed Timer.
   - `plot_results.py`: Generates the 4 SVG/PNG comparison charts in `results/`.

7. **[`app.py`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/app.py)**
   - Lightweight multi-threaded Python HTTP & REST API server (`http://localhost:8000`) exposing `/api/state`, `/api/step`, `/api/preset`, `/api/update_counts`, and `/api/vision_analyze`.

8. **[`static/index.html`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/static/index.html), [`static/style.css`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/static/style.css) & [`static/app3d.js`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/static/app3d.js)**
   - Full-screen **3D Indian Road Junction Simulator** built with Three.js (`buildLofted3DBody` 10-vertex multi-section 3D automotive meshes, clearcoat paint, flush windshields, baked Indian grilles, and HSRP number plates).
   - Features an **Expandable & Drag-Resizable 4-Camera Live CCTV Control Room Dock** (`CAM-A..D`) running real-time **TensorFlow.js `COCO-SSD` + RGB Pixel 108 Ambulance Detection**.

---

## 📈 6. Experimental Benchmark Summary

Evaluated over **50 consecutive decision cycles** starting from the Problem Statement state (`A=30, B=10, C=20, D=5`):

| Metric | Present Fixed Timer (30s) | Tabular Q-Learning | Deep Q-Network (DQN) | Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Average Waiting Queue** | `18.64 vehicles` | **`10.10 vehicles`** | **`10.16 vehicles`** | **+45.8% Queue Reduction** |
| **Average Waiting Delay** | `69.18 seconds` | **`33.38 seconds`** | **`36.01 seconds`** | **+51.8% Delay Reduction** |
| **108 Ambulance Preemption** | Up to `90s` cycle wait | **Immediate (`0s` cycle wait)** | **Immediate (`0s` cycle wait)** | **100% Priority Override** |
| **Night Low-Traffic Mode** | Fixed `30s` red stops | **Auto Yellow Blinker** | **Auto Yellow Blinker** | **Zero Wasted Stops** |

---

## 🚀 7. Installation & How to Run

### Option A: Instant 1-Click 3D Browser Mode (No Terminal Needed)
Simply open **[`static/index.html`](file:///c:/Users/ASUS/Desktop/Machience%20learning%20project/static/index.html)** directly in Google Chrome or Microsoft Edge.
- The 3D Indian Junction, live traffic streams, 108 Ambulance detector, and client-side RL engine run immediately!

### Option B: Full Python Backend + Training Pipeline
```bash
# 1. Clone the repository
git clone https://github.com/Sharma-Vansh/Smart-Traffic-RL-3D-Simulator.git
cd Smart-Traffic-RL-3D-Simulator

# 2. (Optional) Install Python dependencies
pip install -r requirements.txt

# 3. Train both DQN and Tabular Q-Learning models (60 episodes)
python train.py --algo both --episodes 60

# 4. Run Problem Statement [A=30, B=10, C=20, D=5] & 50-Cycle Benchmark
python evaluate.py

# 5. Generate comparison charts in results/
python plot_results.py

# 6. Launch the 3D Simulator Web Server
python app.py
```
Then open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

## 🎓 Academic Credit
Developed as an AI & Reinforcement Learning Engineering Project at **ITM University, Gwalior**.
Questions, feedback, and pull requests are welcome!
