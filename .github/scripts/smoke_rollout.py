"""One CPU-only seeded episode with the trusted, unchanged best checkpoint."""
import os
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage

ROOT = Path(__file__).resolve().parents[2]


def make_env():
    return Monitor(gym.make('CarRacing-v2', continuous=True, render_mode='rgb_array'))


def main():
    torch.set_num_threads(2)
    env = VecFrameStack(VecTransposeImage(DummyVecEnv([make_env])), n_stack=4)
    try:
        env.seed(100)
        obs = env.reset()
        assert obs.shape == (1, 12, 96, 96) and obs.dtype == np.uint8
        frame = env.render()
        assert isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[-1] == 3
        # Load only the repository's own trusted model; this is normal SB3 deserialization.
        model = PPO.load(str(ROOT / 'models/best_model/best_model.zip'), env=env, device='cpu')
        assert str(model.device) == 'cpu' and model.num_timesteps == 350000
        reward_sum = 0.0
        for step in range(1, 1001):
            action, _ = model.predict(obs, deterministic=True)
            assert action.shape == (1, 3) and np.isfinite(action).all()
            assert env.action_space.contains(action[0])
            obs, reward, done, _ = env.step(action)
            assert np.isfinite(reward).all() and obs.shape == (1, 12, 96, 96)
            reward_sum += float(reward[0])
            if done[0]:
                assert np.isfinite(reward_sum)
                print(f'PASS: CPU rollout terminated after {step} steps; reward={reward_sum:.2f} (smoke check, no performance threshold)')
                break
        else:
            raise AssertionError('Episode did not terminate within the 1,000-step time limit')
    finally:
        env.close()


if __name__ == '__main__':
    main()
