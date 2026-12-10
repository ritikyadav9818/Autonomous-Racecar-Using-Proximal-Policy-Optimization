"""Read-only portfolio checks. No Gymnasium dependency or model unpickling."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
RECORDED = ROOT / 'results/recorded'


def check(name, fn):
    fn()
    print(f'PASS: {name}', flush=True)


def syntax():
    for name in ('train.py', 'evaluate.py', 'record_agent.py', 'plot_results.py'):
        p = ROOT / name
        ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
    for p in (ROOT / '.github/scripts').glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'), filename=str(p))


def rows(filename):
    with (RECORDED / filename).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def checkpoint_manifest():
    data = rows('checkpoint_manifest.csv')
    assert len(data) == 12
    assert sorted(int(r['timesteps']) for r in data) == sorted([*range(200000, 2000001, 200000), 350000, 2002944])
    assert all(r['target_timesteps'] == '2000000' and r['seed'] == '42' and r['parallel_envs'] == '4' and r['sb3'] == '2.3.2' for r in data)
    assert len({r['policy_sha256'] for r in data}) == len(data)
    assert all(re.fullmatch(r'[0-9a-f]{64}', r[k]) for r in data for k in ('sha256', 'policy_sha256'))


def model():
    best = next(r for r in rows('checkpoint_manifest.csv') if r['archive'] == 'best_model.zip')
    p = ROOT / 'models/best_model/best_model.zip'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == best['sha256']
    with ZipFile(p) as z:
        assert z.testzip() is None
        metadata = json.loads(z.read('data'))
        assert metadata['num_timesteps'] == 350000
        assert metadata['observation_space']['_shape'] == [12, 96, 96]
        assert metadata['action_space']['_shape'] == [3]
        raw = z.read('policy.pth')
        assert hashlib.sha256(raw).hexdigest() == best['policy_sha256']
        weights = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    assert all(torch.isfinite(t).all() for t in weights.values())
    for k, v in weights.items():
        if k.startswith('features_extractor.'):
            assert torch.equal(v, weights['pi_' + k]) and torch.equal(v, weights['vf_' + k])
    torch.set_num_threads(2)
    obs = np.random.default_rng(42).integers(0, 256, (8, 12, 96, 96), dtype=np.uint8)
    with torch.inference_mode():
        h = torch.from_numpy(obs).float() / 255.0
        for i, stride in ((0, 4), (2, 2), (4, 1)):
            prefix = f'features_extractor.cnn.{i}'
            h = F.relu(F.conv2d(h, weights[prefix + '.weight'], weights[prefix + '.bias'], stride=stride))
        h = F.relu(F.linear(h.flatten(1), weights['features_extractor.linear.0.weight'], weights['features_extractor.linear.0.bias']))
        action = F.linear(h, weights['action_net.weight'], weights['action_net.bias'])
        value = F.linear(h, weights['value_net.weight'], weights['value_net.bias'])
        assert action.shape == (8, 3) and value.shape == (8, 1)
        assert torch.isfinite(action).all() and torch.isfinite(value).all()


def evaluations():
    data = rows('periodic_evaluations.csv')
    groups = defaultdict(list)
    for r in data:
        step, episode, reward, length = int(r['timestep']), int(r['episode']), float(r['reward']), int(r['length'])
        assert math.isfinite(reward) and 1 <= length <= 1000
        groups[step].append((episode, reward))
    assert sorted(groups) == list(range(50000, 2000001, 50000))
    assert all(sorted(e for e, _ in g) == list(range(1, 6)) for g in groups.values())
    means = {s: np.mean([r for _, r in g]) for s, g in groups.items()}
    summary = json.loads((ROOT / 'results/training_summary.json').read_text())
    assert max(means, key=means.get) == summary['evaluation']['best_timestep'] == 350000
    assert round(float(means[350000]), 2) == summary['evaluation']['best_mean_reward'] == 569.18
    assert round(float(means[2000000]), 2) == 207.73


def scalars():
    data = rows('training_scalars.csv')
    assert len(data) == 3010
    assert all(math.isfinite(float(r['value'])) and 0 <= int(r['timestep']) <= 2002944 for r in data)
    reward = sorted((int(r['timestep']), float(r['value'])) for r in data if r['tag'] == 'rollout/ep_rew_mean')
    prev = reward[0][1]
    smooth = []
    for s, v in reward:
        prev = 0.85 * prev + 0.15 * v
        smooth.append((s, prev))
    peak = max(smooth, key=lambda p: p[1])
    assert peak[0] == 835584 and round(peak[1], 2) == 375.56
    ev = max((int(r['timestep']), float(r['value'])) for r in data if r['tag'] == 'train/explained_variance')
    assert ev[0] == 2000000 and round(ev[1], 3) == 0.987


def references(skip_original_media=False):
    missing_allowed = {'videos/gameplay.gif', 'results/environment_samples.png'} if skip_original_media else set()
    for p in [ROOT / 'README.md', *sorted((ROOT / 'docs').glob('*.md'))]:
        text = p.read_text(encoding='utf-8')
        for match in re.finditer(r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"', text):
            dest = match.group(1) or match.group(2)
            if dest.startswith(('https://', 'http://', '#')):
                continue
            target = (p.parent / dest.split('#')[0]).resolve()
            assert target.is_relative_to(ROOT)
            if target.relative_to(ROOT).as_posix() not in missing_allowed:
                assert target.exists(), f'{p.name}: {dest}'


def media(skip_original_media=False):
    import xml.etree.ElementTree as ET
    for path in (ROOT / 'docs/assets').glob('*.svg'):
        assert ET.parse(path).getroot().tag == '{http://www.w3.org/2000/svg}svg'
    with Image.open(ROOT / 'docs/assets/gameplay-preview.gif') as im:
        assert im.format == 'GIF' and im.n_frames > 250 and im.size == (360, 240)
        duration = 0
        for i in range(im.n_frames):
            im.seek(i)
            im.load()
            duration += im.info.get('duration', 0)
        assert 32000 <= duration <= 35000
    for name in ('entropy_curve.png', 'evaluation_rewards.png', 'explained_variance.png', 'reward_curve.png', 'training_time.png'):
        with Image.open(ROOT / 'results' / name) as im:
            assert im.format == 'PNG'
            im.verify()
    assert (ROOT / 'videos/gameplay.mp4').stat().st_size == 2777294
    if not skip_original_media:
        with Image.open(ROOT / 'videos/gameplay.gif') as im:
            assert im.format == 'GIF' and im.n_frames > 1
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
        with Image.open(ROOT / 'results/environment_samples.png') as im:
            assert im.format == 'PNG'
            im.verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-upload-audit', action='store_true', help='Only for a partial uploaded copy: exclude two transcoded/missing original media files. Never used by CI.')
    args = parser.parse_args()
    if args.local_upload_audit:
        print('PARTIAL MEDIA AUDIT: original GIF and montage excluded; CI checks both.')
    for name, fn in [('Python syntax', syntax), ('Checkpoint manifest', checkpoint_manifest), ('Best model integrity and tensor inference', model), ('Periodic evaluations', evaluations), ('Training scalar export', scalars), ('Documentation paths', lambda: references(args.local_upload_audit)), ('Media and SVG checks', lambda: media(args.local_upload_audit))]:
        check(name, fn)
    print('7 check groups passed' + (' (partial uploaded media scope)' if args.local_upload_audit else ''))
