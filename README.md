# Autonomous Highway Driving with Deep Reinforcement Learning

**Student:** Omar Elhalabi 
**Course:** CMP4501 — Intr. to artificial intel.&Expert sys. 
**Project track:** Option A — Autonomous Driving with Highway-Env  
**Algorithm:** Proximal Policy Optimization (PPO)  
**Environment:** `highway-v0` (Gymnasium + highway-env)

---

## Visual proof — training evolution

![Training evolution](assets/evolution.gif)

| Stage | Checkpoint | Description |
|-------|------------|-------------|
| Untrained | `checkpoint_000pct` | Random / pre-learning behaviour |
| Half-trained | `checkpoint_025pct` | Partial policy, visible mistakes |
| Fully trained | `checkpoint_100pct` | Final PPO policy |

---

## Executive summary

This project trains a single autonomous vehicle in dense highway traffic to drive **fast**, stay **lane-disciplined**, and **avoid collisions**. A **custom multi-objective reward** replaces the default highway-env shaping. **PPO** (Stable-Baselines3) learns on **CPU-only** hardware with **TensorBoard** monitoring, **five fractional checkpoints** (0–100%), and automated **performance metrics** for the report.

---

## How to run

### 1. Setup

```bash
cd "Autonomous Driving_2285821_github"
bash setup.sh              # first time only (~2–5 min)
source .venv/bin/activate
```

### 2. Train (TensorBoard + checkpoints)

```bash
python -m src.train
# Optional: tensorboard --logdir logs/tensorboard
```

Saves checkpoints to `models/`:

- `checkpoint_000pct.zip` — 0%
- `checkpoint_025pct.zip` — 25%
- `checkpoint_050pct.zip` — 50%
- `checkpoint_075pct.zip` — 75%
- `checkpoint_100pct.zip` — 100%

### 3. Plot training curve

```bash
python -m src.plot_results
```

Output: `assets/reward_plot.png`

### 4. Evaluate and export metrics

```bash
python -m src.evaluate
```

Output: `assets/training_metrics.json` (used in the table below)

### 5. Record evolution GIF

```bash
python -m src.record_video
```

Output: `assets/evolution.gif`

### Full pipeline

```bash
python run_pipeline.py
```

### Print metrics table for README

```bash
python -m src.generate_report
```

Copy the printed Markdown table into the **Performance metrics** section above.

---

## Performance metrics

Evaluation over **20 episodes** per checkpoint (`python -m src.evaluate`). Full results: `assets/training_metrics.json` (latest pipeline run).

| Metric | 0% (untrained) | 25% (half-trained) | 100% (fully trained) |
|--------|----------------|--------------------|-----------------------|
| **Average reward** | 12.86 | 20.04 | **23.79** |
| **Average speed (m/s)** | 21.85 | 20.03 | **20.30** |
| **Collision rate** | 35.0% | 0% | **0%** |
| **Average episode length** | 29.7 | 40.0 | **40.0** |

**Fully trained summary (100% checkpoint)**

| Metric | Value |
|--------|-------|
| Average reward | 23.79 |
| Average speed (m/s) | 20.30 |
| Collision rate | 0.0 |
| Average episode length | 40.0 |

### Training analysis graph

![Reward vs training steps](assets/reward_plot.png)

**Commentary:**

- **Early training (0% checkpoint):** Evaluation reward is low and variable; the untrained policy collides in **35%** of episodes with shorter episodes (**~29.7 steps**).
- **Mid training (25% checkpoint):** Reward reaches **~20.0** with **0% collision rate** and full **40-step** episodes, but behaviour is still less consistent than the final policy (see evolution GIF).
- **Late training (100% checkpoint):** Returns improve to **23.79** with **0% collisions** and lower variance (σ ≈ **1.15**), indicating a stable speed–safety balance.
- **Training curve:** `reward_plot.png` reflects the latest pipeline run (**80,000** training timesteps in `src/config.py`; **1,147** logged episodes). The CSV was de-interleaved from mixed run order; the plot shows two contiguous time windows (early **30–25,078** and late **66,856–81,910**) without a connecting line across the logging gap.
- **TensorBoard:** `tensorboard --logdir logs/tensorboard` — inspect `custom/episode_reward`, `custom/collision`, and PPO losses.

---

## Methodology

### a. Custom reward function

The built-in highway-env reward is **disabled** (`collision_reward`, `high_speed_reward`, etc. set to 0). Shaping is applied in `src/custom_reward.py` via `CustomHighwayRewardWrapper`.

\[
R_t = w_s \phi_{\text{speed}}(v_t) + w_l \phi_{\text{lane}}(\ell_t) + w_h \phi_{\text{headway}}(d_t) + w_a \phi_{\text{survival}} - w_c \mathbb{1}_{\text{collision}} - w_{lc} \mathbb{1}_{\Delta\text{lane}}
\]

| Term | Definition | Role |
|------|------------|------|
| \(\phi_{\text{speed}}\) | Linear map of \(v_t\) into \([0,1]\) between 20–30 m/s | Encourages efficient progress |
| \(\phi_{\text{lane}}\) | \(\ell_t / (L-1)\) for lane index \(\ell_t\), \(L\) lanes | Right-lane discipline |
| \(\phi_{\text{headway}}\) | 1 if gap \(\geq 12\) m; 0 if \(\leq 3\) m; linear between | Safe following distance |
| \(\phi_{\text{survival}}\) | 1 while not crashed | Dense learning signal each step |
| \(\mathbb{1}_{\text{collision}}\) | 1 on crash | Hard safety penalty |
| \(\mathbb{1}_{\Delta\text{lane}}\) | 1 when lane id changes | Reduces erratic weaving |

**Default weights** (`src/config.py`): \(w_s{=}0.35\), \(w_l{=}0.20\), \(w_h{=}0.25\), \(w_a{=}0.15\), \(w_c{=}1.0\), \(w_{lc}{=}0.05\).

**Justification:** Highway driving is inherently multi-objective. Separating speed, lane, and headway terms makes trade-offs explicit and debuggable, unlike a single opaque scalar from the default env. The headway term addresses tailgating; the lane term encodes discipline; the collision penalty prioritizes safety over reward hacking.

### b. Algorithm and model — why PPO over DQN?

| Criterion | PPO | DQN |
|-----------|-----|-----|
| Policy type | On-policy actor–critic | Off-policy value-based |
| Action space | Natural fit for **DiscreteMetaAction** | Requires discrete Q over actions |
| Stability | Clipped surrogate objective reduces collapse | Sensitive to replay, tuning |
| Continuous control extension | Extends to continuous actions | Poor fit without discretization |
| Sample efficiency | Moderate; acceptable on CPU with vectorized env | Often better per step but harder to tune here |

**Why PPO was selected:** `highway-v0` uses a **discrete** high-level action set (lane left/right, faster/slower, idle). PPO learns a **stochastic policy** that explores safely in traffic, trains reliably with Stable-Baselines3 defaults, and is the **recommended** algorithm in highway-env documentation for kinematic observations. DQN can work but often needs more careful replay-buffer tuning and can oscillate when rewards are dense and normalized.

**Policy type:** `MlpPolicy` (Stable-Baselines3), `device="cpu"`.

**Network architecture** (`policy_kwargs.net_arch` in `src/config.py`):

| Head | Hidden layers | Activation |
|------|---------------|------------|
| Policy (pi) | 128 → 128 | ReLU (SB3 default) |
| Value (vf) | 128 → 128 | ReLU (SB3 default) |

**Key hyperparameters** (`src/config.py` + `src/train.py`):

| Hyperparameter | Value |
|----------------|-------|
| Environment | `highway-v0` |
| Algorithm | PPO (`stable_baselines3.PPO`) |
| Policy | `MlpPolicy` |
| Total timesteps | 80,000 |
| Parallel envs | 1 (`DummyVecEnv`) |
| Learning rate | `3e-4` |
| Rollout steps (`n_steps`) | 512 |
| Batch size | 64 |
| Epochs per update (`n_epochs`) | 5 |
| Discount \(\gamma\) | 0.99 |
| GAE \(\lambda\) | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient (`ent_coef`) | 0.01 |
| Value-function coefficient (`vf_coef`) | 0.5 |
| Max gradient norm | 0.5 |
| Checkpoints saved | `checkpoint_000pct`, `checkpoint_025pct`, `checkpoint_050pct`, `checkpoint_075pct`, `checkpoint_100pct` |
| Device | CPU |

### c. States and actions

**Observations (Kinematics):** Matrix of nearby vehicles (ego + neighbours), features per vehicle:

`presence`, `x`, `y`, `vx`, `vy`, `cos_h`, `sin_h` — ego-centric, normalized.

**Actions (`DiscreteMetaAction`):**

| Index | Action |
|-------|--------|
| 0 | Lane left |
| 1 | Idle |
| 2 | Lane right |
| 3 | Faster |
| 4 | Slower |

The agent selects one meta-action per second (`policy_frequency=1`); the simulator runs at 15 Hz.

---

## Repository structure

```
├── README.md
├── requirements.txt
├── run_pipeline.py
├── src/
│   ├── config.py           # Hyperparameters and paths
│   ├── custom_reward.py    # Custom reward wrapper
│   ├── utils.py            # Env factory, episode stats
│   ├── callbacks.py        # Checkpoints + CSV metrics
│   ├── train.py            # PPO training + TensorBoard
│   ├── evaluate.py         # Checkpoint evaluation
│   ├── plot_results.py     # reward_plot.png
│   └── record_video.py     # evolution.gif
├── assets/
│   ├── evolution.gif
│   ├── reward_plot.png
│   └── training_metrics.json
├── models/                 # Checkpoints (generated)
├── logs/                   # TensorBoard + CSV (generated)
└── videos/
```

---

## Challenges and failures

**Challenge 1 — Early collisions and sparse success.**  
Initially the agent collided within the first few seconds because exploration favored aggressive lane changes without headway awareness.

**Fix:** Increased headway weight \(w_h\) and collision penalty \(w_c\); added \(\phi_{\text{survival}}\) for per-step signal. Checkpoints at 25% and 50% were used to verify gradual improvement in `record_video.py`.

**Challenge 2 — Reward hacking via lane weaving.**  
The agent occasionally oscillated between lanes to harvest lane-related reward.

**Fix:** Added lane-change penalty \(\mathbb{1}_{\Delta\text{lane}}\) with weight \(w_{lc}=0.05\).

**Challenge 3 — CPU training time.**  
Full training is slow on a laptop without GPU.

**Fix:** Use **1 parallel env**, **25 traffic vehicles**, and a **128×128** MLP on CPU. Run `bash setup.sh` then `python run_pipeline.py` to regenerate checkpoints, metrics, plots, and the evolution GIF.

---

## Dependencies

- Python 3.9+
- [Gymnasium](https://gymnasium.farama.org/)
- [highway-env](https://highway-env.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- PyTorch (CPU), NumPy, Matplotlib, TensorBoard, imageio, pandas

---

## License and acknowledgements

Course project for CMP4501. Environment: [Farama Foundation HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv). RL library: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
