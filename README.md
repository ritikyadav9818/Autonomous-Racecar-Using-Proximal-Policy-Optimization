<div align="center">

# Autonomous Race Car using PPO

<img src="docs/assets/header.svg" alt="Autonomous Race Car — a complete stylized circuit" width="100%" />

**Pixel-based autonomous driving in a simulated racing environment using deep reinforcement learning.**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20RL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.3.2-44798B?style=flat-square)](https://stable-baselines3.readthedocs.io/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29.1-438A5E?style=flat-square)](https://gymnasium.farama.org/)
[![PPO](https://img.shields.io/badge/Algorithm-PPO-D9424B?style=flat-square)](https://arxiv.org/abs/1707.06347)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![CPU CI](https://github.com/ritikyadav9818/autonomous-racecar-using-proximal-policy-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/ritikyadav9818/autonomous-racecar-using-proximal-policy-optimization/actions/workflows/ci.yml)

[Overview](#overview) · [Demo](#demo) · [Architecture](#architecture) · [Results](#results) · [Getting started](#getting-started)

</div>

## Overview

A Proximal Policy Optimization (PPO) agent learns to control steering, acceleration and braking directly from rendered track images in Gymnasium's `CarRacing-v2`. The training pipeline uses a convolutional actor–critic policy, four parallel environments, four-frame stacking and a linearly decaying learning rate. The repository includes the best saved policy, training plots and recorded gameplay, so training from scratch is not required to try the agent.

| Training timesteps | Best periodic mean | Post-training evaluation* | Parallel environments |
| :---: | :---: | :---: | :---: |
| **2,002,944** | **569.18** | **325.68** | **4** |
| 2M target | 5 episodes, at 350K | 20 episodes, mean reward | Frame stack: 4 |

*The post-training evaluation is a separate recorded 20-episode run of the saved best model, not a formal independent test set or a new experiment. Track independence from training has not been established.*

> **Simulation research project.** The model has not been evaluated on a real vehicle. The saved rewards vary substantially between episodes; neither a peak reward nor a successful recording establishes reliable autonomous driving.

## Demo

<div align="center">

<img src="docs/assets/gameplay-preview.gif" width="420" alt="Gameplay preview derived from the original recorded agent video" />

</div>

The preview is downsampled from the original 1,000-frame, 30 fps recording. Its final overlay reports **881.13 reward**. It illustrates a selected successful attempt, not a typical episode or a live simulation. [Original MP4](videos/gameplay.mp4) · [Original GIF](videos/gameplay.gif)

![Recorded environment samples](results/environment_samples.png)

The original sample montage shows six points in the recorded drive. The banner's closed circuit is decorative, not a map of a particular evaluated track.

## Features

| Component | Implementation |
| --- | --- |
| Environment | Gymnasium CarRacing-v2, continuous control; 1,000-step episode limit |
| Observations | 96 × 96 RGB images, transposed and stacked into 12 × 96 × 96 tensors |
| Policy | Stable-Baselines3 PPO with CnnPolicy and a shared CNN feature extractor |
| Training | Four SubprocVecEnv environments; 4,096 transitions per rollout |
| Evaluation | Five deterministic episodes every 50,000 timesteps; best mean checkpoint saved |
| Checkpoints | Intermediate saves every 200,000 timesteps; final save after training |
| Recording | Selects the highest-reward attempt from 20 attempts and exports GIF, MP4 and sample frames |
| Evidence | Original result summary, plots, numeric scalar exports and checkpoint metadata manifest |

## Architecture

![PPO actor-critic and training workflow](docs/assets/architecture.svg)

The frame stack gives the policy consecutive visual observations. A shared convolutional extractor processes the input into 512 features; the actor produces parameters for continuous actions and the critic predicts a scalar state value. PPO updates the policy from collected rollouts using generalized advantage estimation and its clipped objective. Periodic deterministic evaluations select the best saved checkpoint.

The training code saves a final archive as well as intermediate checkpoints. Both `evaluate.py` and `record_agent.py` use `models/best_model/best_model.zip` by default, rather than the final archive.

## Technology stack

| Layer | Tools |
| --- | --- |
| Reinforcement learning | Stable-Baselines3 2.3.2, PPO |
| Environment | Gymnasium 0.29.1, Box2D, Pygame |
| Neural network | PyTorch, convolutional actor–critic |
| Evaluation | NumPy, TensorBoard, matplotlib |
| Media | Pillow, imageio, FFmpeg |
| Plotting | TensorFlow (legacy event-log reader used by `plot_results.py`) |
| Validation | Static and artifact checks, CPU rollout CI |

## Results

All results below refer to the **recorded two-million-step training run**. The supplied checkpoint metadata consistently records a 2M target, seed 42 and four environments. No model was retrained for this repository update.

### Recorded performance

| Metric | Recorded value | Evidence |
| --- | ---: | --- |
| Actual training timesteps | 2,002,944 | Final archive metadata and summary |
| Training episodes | 2,024 | Training summary |
| Highest training episode reward | 920.00 | Training summary |
| Best periodic evaluation mean | 569.18 at 350,000 steps | Five-episode raw evaluation export |
| Last periodic evaluation mean | 207.73 at 2,000,000 steps | Five-episode raw evaluation export |
| Post-training evaluation mean | 325.68 | Separate 20-episode summary, best model |
| Post-training standard deviation | 257.64 | Separate 20-episode summary |
| Post-training median | 192.60 | Separate 20-episode summary |
| Post-training reward range | 23.67–881.13 | Separate 20-episode summary |
| Post-training mean episode length | 932.8 | Separate 20-episode summary |

[Original summary](results/training_summary.json) · [Periodic evaluation data](results/recorded/periodic_evaluations.csv) · [Checkpoint manifest](results/recorded/checkpoint_manifest.csv)

### Training and periodic evaluation

| Training reward | Periodic evaluation reward |
| :---: | :---: |
| [![Training reward curve](results/reward_curve.png)](results/reward_curve.png) | [![Evaluation reward curve](results/evaluation_rewards.png)](results/evaluation_rewards.png) |

The exported TensorBoard scalars reproduce the original plotting script's exponential smoothing (weight 0.85), with a smoothed training-reward peak of **375.56 at 835,584 steps**. Separately, the periodic five-episode evaluation reached its highest recorded mean at **350,000 steps**. The evaluation curves fluctuate, and training for more timesteps did not consistently improve the recorded evaluation mean.

### Policy diagnostics

| Entropy loss | Explained variance |
| :---: | :---: |
| [![Entropy loss](results/entropy_curve.png)](results/entropy_curve.png) | [![Explained variance](results/explained_variance.png)](results/explained_variance.png) |

The plotted entropy loss changes over training; it does not prove policy convergence. Explained variance ends near 0.987 in the exported log, indicating good fit to the returns measured by the critic in that setting. It does not establish high driving reward or generalization.

### Milestones

![Training progress at 200K intervals](results/training_time.png)

The chart shows timestep intervals and last-20-episode training rewards, not wall-clock training time. See the original summary for all ten milestone values. The 200K-step model archives were checked locally and are deliberately kept out of the public repository.

[Detailed results and evidence provenance](docs/RESULTS.md)

## Training configuration

| Parameter | Value |
| --- | --- |
| Algorithm / policy | PPO / CnnPolicy |
| Training seed | 42 |
| Parallel environments | 4 |
| Rollout length per environment | 1,024 |
| Batch size / epochs | 64 / 10 |
| Learning rate | Linear schedule, 3e-4 to 0 |
| Gamma / GAE lambda | 0.99 / 0.95 |
| Clip range | 0.2 |
| Value loss coefficient | 0.5 |
| Maximum gradient norm | 0.5 |
| Frame stack | 4 |
| Training target | 2,000,000 timesteps |
| Evaluation / checkpoint interval | 50,000 / 200,000 timesteps |

The saved metadata records Python 3.10.11, PyTorch 2.11.0+cu128, SB3 2.3.2, Gymnasium 0.29.1 and NumPy 1.26.4 on Windows. These are provenance details, not a fully locked runtime environment. See [setup](docs/SETUP.md).

## Project structure

```text
autonomous-racecar-using-proximal-policy-optimization/
├── .github/
│   ├── scripts/                # Artifact checks and CPU rollout
│   └── workflows/ci.yml
├── docs/
│   ├── assets/                 # Banner, architecture, gameplay preview
│   ├── SETUP.md
│   ├── RESULTS.md
│   ├── TESTING.md
│   └── OFFLINE_PREVIEW.md
├── models/
│   └── best_model/best_model.zip
├── results/
│   ├── recorded/               # Numeric evidence and checkpoint manifest
│   ├── training_summary.json
│   └── *.png                   # Original plots and samples
├── videos/                     # Original GIF and MP4
├── train.py
├── evaluate.py
├── record_agent.py
├── plot_results.py
├── requirements.txt
├── requirements/ci.txt
├── .gitignore
├── LICENSE
└── README.md
```

Local `logs/`, intermediate checkpoints and the final model are not needed to run the best saved policy. Keep them backed up outside Git. The original plotting script requires the raw logs, which are not tracked in the public repository; the new numeric exports provide inspectable evidence without those raw logs.

## Getting started

Use Python 3.10 and a clean environment. See [full setup instructions](docs/SETUP.md) for Windows, Linux and GPU compatibility.

```powershell
git clone https://github.com/ritikyadav9818/autonomous-racecar-using-proximal-policy-optimization.git
cd autonomous-racecar-using-proximal-policy-optimization
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/ci.txt
```

Run a one-episode CPU smoke test using the existing best model (no training or result writes):

```powershell
.\.venv\Scripts\python.exe .github/scripts/smoke_rollout.py
```

The original evaluation script runs 20 episodes and **updates `results/training_summary.json`**. Run it on a scratch copy if preserving the historical results:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

For training, recording and original plot reproduction, install the original `requirements.txt` in an appropriate separate environment; read the setup guide first. Training can overwrite the saved best model and historical summary. No retraining is required for this portfolio update.

## Testing and reproducibility

The [CPU CI workflow](.github/workflows/ci.yml) checks repository artifacts, saved policy tensor computation and a complete bounded CarRacing episode using SB3 on CPU. It does not retrain or assert a target score. See [testing](docs/TESTING.md) for local audit results and the distinction between numerical checks and actual environment inference. The original GPU training environment has not been recreated by this update.

## Limitations and future work

- Results are from simulation, one recorded training run, and limited evaluation episodes; the separate 20-episode reward standard deviation is large.
- Checkpoint selection uses the highest observed five-episode mean, which may favor a noisy estimate. The final archive is not established to be superior or inferior to the best archive on a common new test set.
- Entropy loss, explained variance and training reward do not by themselves prove convergence or generalization.
- The original evaluation and recording scripts use different reset/selection procedures. Their scores should not be conflated. The evaluation script's displayed per-episode seed labels are not proof of per-episode reseeding.
- No real-world driving, multi-seed comparison or deployment safety evaluation is claimed.

**Future work:** compare saved checkpoints on a fixed track-seed suite; report multiple independent runs; examine reward variability; explore alternate hyperparameters; and consider an interactive demo. None is claimed as implemented.

## Documentation

| Guide | Contents |
| --- | --- |
| [Setup](docs/SETUP.md) | CPU/GPU, dependencies and original scripts |
| [Results](docs/RESULTS.md) | Verified evidence, metric definitions and caveats |
| [Testing](docs/TESTING.md) | Artifact validation, CPU rollout and limits |
| [Browser preview proposal](docs/OFFLINE_PREVIEW.md) | Static recorded demo scope |

## Author

**Ritik Yadav** — Deep reinforcement learning project exploring pixel-based control and experimental policy evaluation.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

Built using [Gymnasium](https://gymnasium.farama.org/), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and PyTorch. PPO is described in [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (Schulman et al., 2017).
