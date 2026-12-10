# SECI: Benchmarking Social Event Fidelity in Brain-Conditioned Video Understanding and Reconstruction

SECI represents four seconds of a filmed interaction as a graph over five time bins. Each record describes the visible actors, their observable behavior and affect, and directed relations between them. The benchmark asks which parts of that graph can be recovered from a viewer's EEG and fMRI, and which survive video reconstruction. NeuroSECI is the reference model.

The [SECI dataset](https://huggingface.co/datasets/LYNION28/SECI) contains the graph releases, observation index and independent human annotations. The original stimuli and preprocessed recordings are distributed by the [CineBrain authors](https://huggingface.co/datasets/Fudan-fMRI/CineBrain). Use the CineBrain distribution to obtain those files and cite CineBrain alongside SECI when using the paired data. The repository's MIT license covers its code. The source recordings and footage remain subject to the upstream access terms.

The [paper resource index](https://huggingface.co/datasets/LYNION28/SECI/blob/main/resources/README.md) links the numbered supplements, R1–R5 study files and scorer entry points. The [architecture and modality comparison](benchmarks/decoder-comparison/README.md) accompanies the controlled refits. The [released comparison tables](https://huggingface.co/datasets/LYNION28/SECI/tree/main/benchmarks/decoder-comparison) include matched and exchanged results by seed and query.

## Replay the benchmark

These commands work with Python 3.10 or later and NumPy. They use compact released decisions, candidate ranks or clip-similarity matrices. Run them from the root of this repository.

```sh
python -m pip install numpy
python benchmarks/relation-scoring/replay_relation_scores.py
python benchmarks/human-attention/score_attention.py
python benchmarks/spatial-reconstruction/replay.py
python benchmarks/identity-direction/score_pairs.py benchmarks/identity-direction/frozen-ranks.npz
```

| Directory | What is scored |
| --- | --- |
| `benchmarks/relation-scoring` | Reference actor co-presence and all ordered nonself pairs. The saved trial decisions allow the same masks to be applied to NeuroSECI and the training-frequency baseline. |
| `benchmarks/human-attention` | R1/R2 actor alignment, directed attention agreement and positive-edge coverage on shared manually annotated clips. |
| `benchmarks/hard-pairs` | Fixed visually near and far contrast pairs for affect and relation labels. Candidate membership is defined before neural scoring. |
| `benchmarks/identity-direction` | Direction choices among training clips with the same two actors. The script verifies the locked candidate files before comparing matched and exchanged neural rankings. |
| `benchmarks/spatial-reconstruction` | Four 24-by-24 visual similarity matrices for original and frequency-adjusted retrieval, with matched and exchanged recordings. Pairwise sign permutations keep each of the twelve exchanges intact. |

The spatial control gives 0/24 source clips at rank one with matched recordings under each retrieval rule. The corresponding visual cosine changes by +0.00124 and −0.00914 when moving from exchanged to matched recordings. The graph, actor-direction and visual metrics each measure a different outcome.

The two human blind evaluations can be replayed independently of model fitting. Download the reader-study folders from the [SECI annotation snapshot](https://huggingface.co/datasets/LYNION28/SECI/tree/b894d87b78f6acc8ff190a87c8218076706c6d25) with the path filter below, then run the scorer. It keeps affect and relation choices separate, retains indistinguishable judgments and distinguishes source-verified gaze from conditions where both assessors also verified the donor.

```sh
python -m pip install huggingface_hub
```

```python
from huggingface_hub import snapshot_download

snapshot_download("LYNION28/SECI", repo_type="dataset",
                  revision="b894d87b78f6acc8ff190a87c8218076706c6d25",
                  allow_patterns=["human/blind/*", "human/layered-attention-agreement/*",
                                  "human/online-resource-11/*", "human/r5-gaze-audit/*"],
                  local_dir="data/seci")
```

```sh
python data/seci/human/blind/score_human.py --output blind-results.json
python data/seci/human/layered-attention-agreement/layered_agreement.py --output outputs/agreement
python data/seci/human/online-resource-11/verify_standalone.py
python data/seci/human/online-resource-11/fourth-reader/code/verify_bundle.py
python data/seci/human/r5-gaze-audit/score_r5.py --output outputs/r5.json
```

The first two readers supplied jointly valid graphs for 245 clips. R3 reviewed 200 held-out clips, and R4 followed up on 99 of those clips. Their shared-direction evaluations cover 21 and 27 queries, respectively, with 16 in common. The R5 audit uses one fixed pair and bin in 202 eligible clips from the original 245. The checks run on portable scoring files distributed alongside the annotations.

## Prepare the neural inputs

Install the appropriate CUDA-enabled build of PyTorch for the training machine, then install the package. Download the SECI alignment and graph files to `data/seci/`. The public [dataset card](https://huggingface.co/datasets/LYNION28/SECI) describes the releases. Keep the preprocessed CineBrain archives in their upstream `sub-*/EEG_preprocessed_data.tar` and `sub-*/fMRI_preprocessed_data.tar` layout.

The following downloads only the files needed for cache construction and model evaluation from the paper data snapshot.

```sh
python -m pip install -e . huggingface_hub
```

```python
from huggingface_hub import hf_hub_download

for filename in ("observations.csv", "graphs/original.jsonl", "graphs/revised.jsonl"):
    hf_hub_download("LYNION28/SECI", filename=filename, repo_type="dataset",
                    revision="b894d87b78f6acc8ff190a87c8218076706c6d25",
                    local_dir="data/seci")
```

```sh
python scripts/prepare_features.py --observations data/seci/observations.csv \
    --cinebrain /path/to/CineBrain --output cache/temporal
```

The cache builder selects the participant–clip ranges in `configs/modality-ranges.json`, derived from the original model input manifests. It checks that their intersection matches all paired rows in the released observation index. There are 32,112 eligible EEG rows and 16,200 eligible fMRI rows, with 16,192 paired rows. Each EEG clip produces five bins of seven statistics for 69 recorded rows. Each fMRI clip contains five 18,946-voxel vectors. Cache construction uses temporary disk space for one working feature matrix. Use a new output directory and allow roughly 14 GB of disk space during cache creation.

## Train and score NeuroSECI

Each modality projects its bin features into transformer tokens. The shared encoder feeds time and actor queries. The graph heads predict actor presence, affect, speech activity and directed relations. The episode split keeps all viewers of a clip together. Validation data determine model selection and thresholds. The training wrapper reads the published modality-specific hyperparameters from `settings.json`.

```sh
python train_baseline.py --system fusion --eeg-rows 64 --seed 20261121 \
    --cache cache/temporal --graphs data/seci/graphs/original.jsonl --out outputs/fusion-64-s21
python scripts/reevaluate_graph_checkpoint.py --run-dir outputs/fusion-64-s21 \
    --feature-cache-dir cache/temporal --modalities fusion \
    --graph-targets-jsonl data/seci/graphs/revised.jsonl --graph-target-release v2 \
    --frozen-training-graph-targets-jsonl data/seci/graphs/original.jsonl \
    --output-dir outputs/fusion-64-s21-revised
```

Use `--system eeg`, `fmri` or `fusion` and seeds 20261121, 20261122 and 20261123. For the archived 69-row condition choose `--eeg-rows 69`. The 64-scalp-channel control zeros the last five rows from the start of training and preserves the input shape. The evaluation script reads that choice from the training output, restores prediction order within grouped batches and can hold training semantics and decision thresholds fixed when changing the reference. Both graph files have pinned SHA-256 digests. Model fitting requires a CUDA GPU and enough host RAM for the dense feature arrays.

To reconstruct the frequency baseline from training annotations, run `python benchmarks/relation-scoring/rebuild_prior.py data/seci/graphs/original.jsonl` after installing the package. To repeat the recording-exchange test, run `python benchmarks/relation-scoring/replay_full_pair_exchange.py benchmarks/relation-scoring/relation-scoring-decisions.npz benchmarks/relation-scoring/test-episodes.json`. To score your own recording-level predictions on the fixed hard pairs, see `python scripts/benchmark_hardneg_score.py compress --help` and `python scripts/benchmark_hardneg_score.py score --help`. The score command expects nine archives named `social-{eeg,fmri,fusion}-{seed}.npz`, each evaluated on the same 1,620 paired test observations.

## Video reconstruction extension

Install the video extras with `python -m pip install -e '.[video]'`. Obtain the relevant CogVideoX model from its publisher. The study uses a frozen video backbone, a learned brain/graph conditioner and a latent graph critic. The training path exports soft graph conditions, caches VAE latents, fits the critic and then trains the conditioner with the selected cycle loss.

| Step | Entrypoint |
| --- | --- |
| Export neural conditions from a trained fusion model | `scripts/export_neuroseci_generation_conditions.py` |
| Cache stimulus latents and fit the critic | `scripts/cache_cogvideox_video_latents.py`, `scripts/train_latent_graph_critic.py` |
| Fit the conditioner and sample with the same conditioning interface | `scripts/train_closed_loop_adapter.py`, `scripts/generate_neuroseci_videos_consistent.py` |
| Render the separate spatial control | `scripts/render_spatial_control.py` |

Each entrypoint accepts `--help`. The spatial control uses the frozen donor assignments in `benchmarks/spatial-reconstruction`, three donor latent grids, fixed null prompts and the same random seed for the two recordings of each target. Rerendering requires a trained CogVideoX-2B conditioner, exported validation conditions and the donor VAE cache. The replay commands above run without model weights.

## Tests

```sh
python -m pip install -e '.[test,video]'
python -m pytest -q tests
```
