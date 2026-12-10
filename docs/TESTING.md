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

## Remaining validation

The local partial-upload audit excludes the original GIF and environment montage (the uploads were transcoded/resized); the default CI checker validates both from the actual repository. The integrated Gymnasium/SB3/Box2D environment and CPU rollout could not be executed in the editing environment because those dependencies were unavailable and installation was blocked. The new CI workflow is prepared but requires its first GitHub run to verify that stack. No fresh 20-episode evaluation, GPU execution, retraining or checkpoint-to-checkpoint driving comparison is claimed. Use the original scripts only in a scratch copy, because they can overwrite saved evidence. See [RESULTS.md](RESULTS.md) for what the historical evaluation proves and does not prove.
