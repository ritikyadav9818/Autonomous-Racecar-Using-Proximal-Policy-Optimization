# Validation scope

The portfolio update does not change the four original Python application scripts, original best model, media, license or original results. It adds an explicit read-only artifact check and CPU environment smoke test. No training is triggered by CI.

## Local checks

The audit inspected all ten 200K checkpoint ZIPs, the best checkpoint and the final checkpoint. All passed CRC/ZIP validation. Their policy tensors loaded with `torch.load(..., weights_only=True)` on CPU; eight synthetic observations per archive produced finite actor means and critic values (96 reconstructed forward passes, not driving episodes). The original Python sources compiled. Numeric evaluation data and the raw log's TFRecord CRCs were checked; the source MP4 and generated GIF were decoded. These checks used the supplied artifacts rather than modifying their weights.

Run from the repository root after following [SETUP.md](SETUP.md):

```bash
python .github/scripts/check_artifacts.py
python .github/scripts/smoke_rollout.py
```

The artifact checker validates source syntax, best-model hash/metadata, finite policy output on synthetic observations, numeric exports and original/added media references. The rollout script loads the trusted published best archive using SB3 on CPU, creates the matching transposed/stacked environment and executes one explicitly seeded episode (maximum 1,000 steps). It checks action bounds, finite outputs/rewards, rendered frame shape and termination. It reports the observed reward without claiming a performance threshold. No historical file is written by either check. Only load model archives from sources you trust: SB3 model deserialization may execute pickle data.

## Validation status and limitations

The repository's seven artifact-check groups and seeded CPU driving smoke tests have been successfully validated through GitHub Actions. Inspected runs completed 1,000 steps with observed rewards of 714.81 and 14.81. Both runs passed the functional checks, but the reward variation means deterministic driving performance has not been established.

This confirms functional model loading and environment execution, rather than general policy performance. No fresh 20-episode evaluation, GPU execution, retraining or checkpoint-to-checkpoint driving comparison is claimed.

See [RESULTS.md](RESULTS.md) for the interpretation and limitations of the recorded experimental results.
