# Setup and reproducibility

Use Python 3.10 for the historical project. The saved archives record Python 3.10.11, PyTorch 2.11.0+cu128, Stable-Baselines3 2.3.2, Gymnasium 0.29.1, NumPy 1.26.4 and cloudpickle 3.1.2 on Windows. The original requirements are preserved; these details do not fully lock the historical environment.

## CPU validation (no NVIDIA driver required)

Windows PowerShell, from the cloned repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/ci.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .github/scripts/check_artifacts.py
.\.venv\Scripts\python.exe .github/scripts/smoke_rollout.py
```

If Box2D cannot build, install SWIG and the relevant C/C++ build tools for your OS; do not upgrade Gymnasium to a version that removes `CarRacing-v2` as a blind fix. On Ubuntu, `sudo apt-get install swig build-essential` provides build prerequisites. See [Gymnasium Box2D setup](https://gymnasium.farama.org/v1.0.0/environments/box2d/) for the build prerequisite explanation; retain the historical Gymnasium version above. On Linux use `python3.10 -m venv .venv` and `.venv/bin/python` instead of the Windows executable. On macOS use a compatible PyTorch CPU build for your architecture from the official installer instructions; the Linux/Windows CPU wheel index command is not asserted to work there.

The CPU smoke-test environment does not require TensorFlow or video encoders. The pinned validation environment has successfully passed artifact verification and the driving smoke test through GitHub Actions on Linux. It remains separate from the original GPU training environment. Local artifact checks also passed on Python 3.13 and PyTorch 2.10 CPU, although Box2D and Stable-Baselines3 were unavailable in that local verification environment.

## Full runtime and GPU training

The original scripts use `requirements.txt`. In a separate environment, install the appropriate PyTorch wheel first, then the original requirements. For RTX 5060 / Blackwell, consult the [official PyTorch installer](https://pytorch.org/get-started/locally/) and [NVIDIA driver information](https://www.nvidia.com/Download/index.aspx) for a supported combination. The recorded archive used cu128; that does not establish compatibility with your present driver. Verify the actual installed runtime and GPU kernel before training:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.ones(4, device='cuda') if torch.cuda.is_available() else 'CPU only')"
```

Avoid changing the working training environment just to test this repository. CPU inference is sufficient for the smoke check.

## Dependency security and compatibility

The historical Python 3.10 environment is preserved for reproducibility. Compatible security updates were applied locally to Certifi, urllib3, fsspec and Werkzeug, followed by a successful CPU driving smoke test.

Some security fixes require newer Python versions. An OpenCV–NumPy dependency conflict also remains in the historical environment. Major upgrades are deferred to preserve the existing training setup. Use trusted local inputs and model archives only.

## Original scripts and outputs

Run from the repository root with dependencies installed:

| Command | Behavior |
| --- | --- |
| `python train.py` | Trains to 2M target; writes checkpoint archives, best model, logs and summary. May overwrite existing evidence. |
| `python evaluate.py` | Evaluates best model for 20 episodes; rewrites part of `results/training_summary.json`. |
| `python record_agent.py` | Selects best of 20 attempts and rewrites original GIF, MP4 and sample montage. |
| `python plot_results.py` | Requires `logs/tensorboard/PPO_2` and `logs/eval/evaluations.npz`; writes original plot files. Uses TensorFlow event reader. |

Use a disposable copy or back up all models/results before running any of the original scripts. The local raw TensorBoard event log and NPZ must be restored to the original expected paths to regenerate the plots; the CSV exports are not direct input to the unchanged plotting script. `tensorboard --logdir logs/tensorboard` can inspect restored logs when TensorBoard is installed. No intermediate or final archive is necessary for the best-model evaluation. Keep local environments, logs and intermediate/final models outside Git.
