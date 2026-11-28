# Product Requirement Document (PRD)
## Smart Traffic Management System (Reinforcement Learning + Computer Vision + 3D Simulation)

---

## 1. Problem Statement

At present, a 4-way road junction has four directions (**A, B, C, and D**). Traditional traffic lights operate on a **fixed timer** set identically for every direction — for example:
- **Direction A:** 30 sec
- **Direction B:** 30 sec
- **Direction C:** 30 sec
- **Direction D:** 30 sec

Alternatively, during night hours or ultra-low-traffic periods, signals switch to a **Blinker Mode** (continuous yellow blinking).

| Direction | Fixed Timer (Present System) | Vehicles Waiting (Example Scenario) | RL Smart Priority Order | Dynamic Green Time Allocated |
| :---: | :---: | :---: | :---: | :---: |
| **Direction A (North)** | 30 sec | **30 vehicles** | **1st Priority** | **34 sec** |
| **Direction B (East)** | 30 sec | **10 vehicles** | **3rd Priority** | **18 sec** |
| **Direction C (South)** | 30 sec | **20 vehicles** | **2nd Priority** | **26 sec** |
| **Direction D (West)** | 30 sec | **5 vehicles** | **4th Priority** | **12 sec** |

### Core Problems with Fixed Timers
1. **Equal Time to Unequal Traffic:** Direction D with only 5 vehicles wastes 30 seconds of green light while 30 vehicles on Direction A and 20 vehicles on Direction C sit idling.
2. **No Emergency Vehicle Intelligence:** An ambulance stuck on Direction B or C behind waiting vehicles must wait for the fixed cycle to complete.
3. **Rigid Night/Low-Traffic Switching:** Fixed timers do not dynamically transition into and out of **Yellow Blinker Mode** based on real-time camera counts.

---

## 2. Proposed AI & Reinforcement Learning Solution

We design and implement an end-to-end **Reinforcement Learning-Based Smart Traffic Management System** coupled with **Camera Vehicle Counting (YOLOv8 / OpenCV)** and an **Interactive 3D City Intersection Simulator (Three.js WebGL)**:

1. **Live Camera Feed & Vehicle Counting (`src/vision_counter.py`):**
   - 4 signal-mounted CCTV cameras (**CAM-A, CAM-B, CAM-C, CAM-D**) capture live video frames of roads A, B, C, and D.
   - The Computer Vision module extracts frames, detects vehicles (`car`, `bus`, `truck`, `motorcycle`) and emergency vehicles (`ambulance`), and outputs real-time queue counts $[q_A, q_B, q_C, q_D]$ and ambulance flags $[\text{amb}_A, \text{amb}_B, \text{amb}_C, \text{amb}_D]$.
2. **Reinforcement Learning Signal Controller (`src/dqn_agent.py` & `src/q_learning_agent.py`):**
   - Observed vehicle counts and waiting times are fed into our **Deep Q-Network (DQN)** and **Tabular Q-Learning** agents.
   - The RL agent selects which direction (**A, B, C, or D**) receives the next Green phase to minimize cumulative vehicle waiting time and queue length, and computes a **Dynamic Green Duration** ($10\text{s} - 35\text{s}$) proportional to the queue density.
3. **Ambulance Priority Preemption:**
   - If an ambulance is detected on any line (`A, B, C, or D`), the **Emergency Preemption Layer** overrides normal scheduling, executes a safe 3-second yellow clearance, and immediately grants Green to the ambulance's road until the emergency vehicle clears the junction.
4. **Automatic Night / Low-Traffic Yellow Blinker Mode:**
   - When total vehicles across all 4 directions fall below the low-traffic threshold ($\sum q_i \le 2$) or during Night Mode, the controller switches all 4 signals (`A, B, C, D`) to **Yellow Blinker Mode**.

---

## 3. Answers to Open Questions (Tech Stack & Architecture)

| Open Question | Recommended Choice | Justification for Project & Viva |
| :--- | :--- | :--- |
| **1. Which programming language should we use?** | **Python 3** (Backend AI/RL/Vision) + **JavaScript ES6** (3D Frontend) | Python is the industry standard for Reinforcement Learning (PyTorch, Gymnasium) and Computer Vision (OpenCV, YOLOv8). JavaScript with Three.js runs 60 FPS 3D graphics directly in any browser. |
| **2. Which technical stack should we use?** | **PyTorch (DQN) + Tabular Q-Learning + OpenCV/YOLOv8 + Python REST Server + Three.js (WebGL) + Chart.js** | Combines authentic Deep RL training, real video/frame vehicle detection, and a zero-install interactive 3D web dashboard. |
| **3. How to show the project in 3D so that it looks real?** | **Three.js 3D City Junction Simulator** (`static/index.html` + `static/app3d.js`) | Renders a 3D 4-way asphalt intersection (A, B, C, D) with 3D cars, buses, flashing 3D ambulances, 3D traffic light poles with glowing Red/Yellow/Green bulbs, 4 live virtual CCTV camera feeds with detection bounding boxes, and Day/Night Blinker lighting. |

---

## 4. Markov Decision Process (MDP) Formulation

The 4-direction traffic control task is modeled as a discrete-time Markov Decision Process $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:

### 4.1 State Space ($\mathcal{S} \in \mathbb{R}^{13}$)
At decision step $t$, the state vector $S_t$ captures all 4 directions ($A, B, C, D$):
$$S_t = \left[ \frac{q_A}{N_{\max}}, \frac{q_B}{N_{\max}}, \frac{q_C}{N_{\max}}, \frac{q_D}{N_{\max}}, \frac{w_A}{W_{\max}}, \frac{w_B}{W_{\max}}, \frac{w_C}{W_{\max}}, \frac{w_D}{W_{\max}}, \text{amb}_A, \text{amb}_B, \text{amb}_C, \text{amb}_D, \frac{\text{phase}}{4} \right]$$
where:
- $q_d \in [0, 40]$: Number of vehicles waiting on direction $d \in \{A, B, C, D\}$ ($N_{\max} = 40$).
- $w_d \in [0, 120]$: Cumulative waiting time (seconds) on direction $d$ ($W_{\max} = 120$).
- $\text{amb}_d \in \{0, 1\}$: Binary indicator (`1` if an ambulance is detected on road $d$, else `0`).
- $\text{phase} \in \{0, 1, 2, 3, 4\}$: Currently active signal state (`0=A, 1=B, 2=C, 3=D, 4=Blinker`).

### 4.2 Action Space ($\mathcal{A} = \{0, 1, 2, 3, 4\}$)
- **$a = 0$**: Grant Green Light to **Direction A (North)**
- **$a = 1$**: Grant Green Light to **Direction B (East)**
- **$a = 2$**: Grant Green Light to **Direction C (South)**
- **$a = 3$**: Grant Green Light to **Direction D (West)**
- **$a = 4$**: Activate **Yellow Blinker Mode** (All 4 directions flashing yellow for low-traffic / night mode)

### 4.3 Dynamic Green Time Allocation
Once direction $d \in \{A, B, C, D\}$ is selected by the RL agent, the green timer duration $T_{\text{green}}(d)$ is dynamically scaled by the camera vehicle count $q_d$:
$$T_{\text{green}}(d) = \text{clip}\left( 10 + 0.8 \times q_d,\; 10\text{ sec},\; 35\text{ sec} \right)$$

### 4.4 Reward Function ($\mathcal{R}$)
The reward function encourages clearing the busiest queues first, preventing starvation on minor roads, using blinker mode only when traffic is minimal, and prioritizing ambulances:
$$R_t = \left( 2.5 \times \text{VehiclesCleared}_t \right) - \left( 0.4 \times \sum_{d \in \{A,B,C,D\}} q_d + 0.15 \times \sum_{d \in \{A,B,C,D\}} w_d \right) - P_{\text{ambulance}} + B_{\text{priority}}$$
where:
- $P_{\text{ambulance}} = 100$ if an ambulance is waiting on a red signal, else $0$.
- $B_{\text{priority}} = +15$ bonus when the agent selects the highest-density queue (e.g., choosing $A=30$ first in the `[30, 10, 20, 5]` scenario).

---

## 5. System Architecture

```text
Machience learning project/
│
├── PRD.md                           # Master Product Requirement Document
├── README.md                        # Setup, Viva Guide & Execution Instructions
├── requirements.txt                 # Python Dependencies
│
├── src/                             # Core AI, RL & Computer Vision Package
│   ├── __init__.py
│   ├── traffic_env.py               # 4-Direction (A, B, C, D) RL Environment + Ambulance + Blinker
│   ├── dqn_agent.py                 # Deep Q-Network (PyTorch + Pure-Python Fallback MLP)
│   ├── q_learning_agent.py          # Tabular Q-Learning Agent (Priority Rank Discretization)
│   ├── baseline.py                  # Fixed-Time (30s each: A=30s, B=30s, C=30s, D=30s) Controller
│   └── vision_counter.py            # Camera Frame Vehicle & Ambulance Counter (YOLOv8/OpenCV + Synthetic)
│
├── static/                          # 3D Web Simulator & Live Control Dashboard
│   ├── index.html                   # Main UI: 3D Viewport, 4 CCTV Feeds, RL Metrics, Controls
│   ├── style.css                    # Modern Dark Glassmorphism Dashboard Theme
│   └── app3d.js                     # Three.js 3D City Junction, Moving Vehicles, Ambulance & Signals
│
├── app.py                           # Backend Server (REST API + 3D Simulator Host)
├── train.py                         # Training Pipeline (DQN & Q-Learning) -> saves models & CSVs
├── evaluate.py                      # Benchmark: Fixed-Time (30s) vs RL Model + Problem Statement Test
└── plot_results.py                  # Generates Comparison Graphs & Charts in results/
```
