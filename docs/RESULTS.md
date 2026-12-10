# Recorded evidence and metric definitions

All published evidence in this project describes the recorded two-million-step training run.

## Provenance

- `results/training_summary.json` (unchanged): recorded 2,002,944 training steps, 2,024 episodes, training episode peak 920.0 and the separate 20-episode best-model evaluation (mean 325.68, standard deviation 257.64, median 192.60, minimum 23.67, maximum 881.13, mean episode length 932.8). Individual episode rewards for the separate evaluation were not supplied; these statistics cannot be independently recomputed from its raw per-episode data.
- `results/recorded/periodic_evaluations.csv`: direct numeric export of the supplied `evaluations.npz`, 40 evaluations × 5 episodes from 50K to 2M. The highest mean is 569.1834858 at 350K; the last is 207.7329782 at 2M. The source NPZ was not a record of the separate 20-episode evaluation.
- `results/recorded/training_scalars.csv`: 3,010 selected numeric scalar records from 6,428 CRC-validated TensorBoard event records. The export preserves timestep, tag and scalar value only, not host identifiers or raw event metadata. The original reward plot uses exponential smoothing `last = 0.85 * last + 0.15 * value`; the maximum is 375.56369 at 835,584 steps. The last recorded explained variance is 0.9871433 at 2,000,000 steps.
- `results/recorded/checkpoint_manifest.csv`: metadata and SHA-256 digests of the ten supplied 200K interval checkpoints, the best archive and final archive. All 12 archives passed ZIP integrity checks; the policy state dicts contain finite tensors and distinct policy-file hashes. Their stored target, seed and environment count are consistent with the recorded run. Metadata consistency supports the provenance; it is not proof of the complete training trajectory. Only the best archive is tracked on GitHub.
- The original MP4 decodes to 1,000 frames, 600 × 400 pixels at 30 fps; its last overlay displays reward 881.13. The lighter preview derives from that MP4, not a new rollout.

## Interpretation

The highest periodic five-episode mean and the separate 20-episode evaluation mean answer different questions. The best training reward (920.0) is another distinct statistic. The last periodic evaluation predates the final archive's 2,002,944 steps; do not label it as a new evaluation of that final archive. Neither saved model has been freshly benchmarked here in a common Gymnasium test environment. Intermediate checkpoint metadata and tensor tests do not establish relative driving performance. Reward variation is material; entropy loss or high explained variance alone is not evidence of convergence. The seed text printed by the original evaluation script does not establish explicit reseeding for each episode.

See the original plots and summary in `results/`. The new numeric exports allow independent inspection of the recorded run without publishing checkpoint archives or machine-specific raw logs.
