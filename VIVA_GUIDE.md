# 🎓 Viva & Project Explanation Guide (Simple Hinglish)
## Smart Traffic Management System (RL + Computer Vision + 3D Indian Junction)

Ye file aapke **College Viva aur Presentation** ke liye simple Hinglish bhasha me banayi gayi hai, taaki aap har file ka use, ML vs DL ka percentage, aur Viva Questions aasani se revise kar sako.

---

## 1. Machine Learning (ML) vs Deep Learning (DL) Kitna (%) Hai?

* **Deep Learning (DL) — `45% Portion`:**
  1. **Deep Q-Network / DQN (`src/dqn_agent.py`):** 3-Layer Neural Network (`13 inputs -> 48 ReLU -> 48 ReLU -> 5 outputs`), Experience Replay Buffer (`10,000` memory), aur Target Network.
  2. **YOLOv8 & COCO-SSD (`src/vision_counter.py` & `static/app3d.js`):** Convolutional Neural Networks (CNN) jo live camera stream me se `Car, Bus, Truck, Bike` detect karte hain.
* **Classical Machine Learning (ML & Tabular RL) — `30% Portion`:**
  1. **Tabular Q-Learning (`src/q_learning_agent.py`):** Continuous vehicle counts ko 4 bins (`Low, Medium, High, Critical`) me divide karke Bellman Q-Table (`results/q_table.json`) update karta hai.
  2. **MDP Environment & Dynamic Timer (`src/traffic_env.py`):** 13-feature normalization, Dynamic Green Time formula ($10 + 0.8 \times \text{count}$), aur Reward/Penalty shaping.
  3. **RGB Pixel Classifier (`static/app3d.js`):** White medical body (`>7.5%`) + Emergency Red/Blue cross/siren (`>0.7%`) pixels se `108 Ambulance` identify karta hai.
* **3D Simulation & Web Engine — `25% Portion`:**
  * **Three.js (WebGL) (`static/app3d.js`, `index.html`, `style.css`):** 3D Indian road junction, `Mahindra Scorpio-N`, `Maruti Swift`, `Tata Nexon.ev`, `DTC Red Bus`, `Bajaj Auto`, aur `108 Force Ambulance`.

---

## 2. Konsi File ka Kya Kaam Hai? (Quick Summary)

| File Name | Simple Bhasha Me Kaam |
| :--- | :--- |
| **`src/traffic_env.py`** | **Chauraha ka Playground (MDP Environment):** 4 directions (`A, B, C, D`) ki queues, waiting time, dynamic green time ($10\text{s}-35\text{s}$), aur RL reward calculate karta hai. |
| **`src/dqn_agent.py`** | **Bada AI Dimaag (Deep Q-Network):** 3-layer Neural Network jo traffic state dekh kar Q-values nikaalta hai, `108 Ambulance` ko immediate Green deta hai, aur raat me ($\le 2$ cars) `Yellow Blinker Mode` lagata hai. |
| **`src/q_learning_agent.py`** | **Chhota AI Dimaag (Tabular Q-Learning):** Register/Table (`q_table.json`) bana kar Bellman equation se seekhta hai. |
| **`src/baseline.py`** | **Purana 30-Second Fixed Timer:** Aaj-kal ke signals ki tarah bina bheed dekhe `A(30s) -> B(30s) -> C(30s) -> D(30s)` chalata hai (comparison ke liye). |
| **`src/vision_counter.py`** | **AI ki Aankhein (Camera Counter):** Live video streams aur uploaded frames se `YOLOv8 / OpenCV` ke zariye gaadiyan aur ambulance count karta hai. |
| **`train.py`** | **Training Script:** `DQN` aur `Q-Learning` dono ko 60 episodes tak train karke `results/` me weights aur CSV save karta hai. |
| **`evaluate.py`** | **Exam / Testing Script:** `[A=30, B=10, C=20, D=5]` problem statement check karta hai aur prove karta hai ki hamara AI waiting time **51.8% kam** karta hai. |
| **`plot_results.py`** | **Graph Generator:** `results/` folder me 4 comparison graphs (`.svg`) banata hai. |
| **`app.py`** | **Python Backend Server:** `http://localhost:8000` par 3D UI aur REST APIs host karta hai. |
| **`static/index.html` & `app3d.js`** | **3D GTA-V Style Simulator & Live CCTV Dock:** 3D Indian vehicles (`Scorpio, Swift, Bus, Auto, 108 Ambulance`) aur expandable 4-camera CCTV feeds chalata hai. |
