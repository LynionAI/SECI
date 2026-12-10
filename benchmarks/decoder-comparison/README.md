# Decoder architecture and modality comparison

Use the same paired observation order and episode split for logistic regression, MLP, TCN, Transformer and the NeuroSECI controlled refit. The training-frequency prior supplies a deterministic baseline. The frozen NeuroSECI model from the original experiments is listed separately as `published` in the graph summaries and `NeuroSECI` in the social summaries. The controlled refit is `neuro` in both.

## Replay the reported tables

Run these commands from the repository root. The table replay uses saved scores and requires only the Python standard library after download.

```sh
python -m pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('LYNION28/SECI', repo_type='dataset', revision='b894d87b78f6acc8ff190a87c8218076706c6d25', allow_patterns=['benchmarks/decoder-comparison/*','graphs/original.jsonl'], local_dir='data/seci')"
B=benchmarks/decoder-comparison
D=data/seci/benchmarks/decoder-comparison
python "$B/replay_tables.py" --results "$D" --out outputs/tables
python -m pip install numpy
python "$B/score_social.py" --rows "$D/data/rows.csv" --queries "$D/social/queries.json" --prior --out outputs/social
```

The two CSVs in `outputs/tables` reproduce the released graph and modality comparisons. Direction accuracy uses half credit for ties, the mean over eligible viewers within a clip and equal weight across clips. The 497 machine queries, 21 R3 shared-direction queries and 27 R4 shared-direction queries have separate denominators. The R3 attention F1 comparison covers 37 common actor pairs. See the [resource index](https://huggingface.co/datasets/LYNION28/SECI/blob/main/resources/README.md) for the human audits.

## Fit and evaluate a decoder

Install the package and run the repository's feature preparation step with the official CineBrain inputs. The commands below use the variables from the previous block. They prepare original graph targets and paired features, compute the graph prior and fit one TCN seed. The training split determines within-participant normalization. The validation split determines epoch and decision thresholds.

```sh
python -m pip install -e .
python "$B/prepare.py" targets --rows "$D/data/rows.csv" --graphs data/seci/graphs/original.jsonl --out cache/paired
for mode in eeg fmri; do
  python "$B/prepare.py" "$mode" --rows "$D/data/rows.csv" --cache cache/temporal --out cache/paired
done
python "$B/score_graph.py" --data cache/paired --prior --out outputs/graph-prior.json
python "$B/train_baselines.py" --data cache/paired --output outputs/runs --mode fusion --families tcn --seeds 20261121 --device cuda
RUN=outputs/runs/tcn-fusion-20261121
python "$B/score_graph.py" --data cache/paired --run "$RUN" --out outputs/graph-tcn.json
python "$B/score_social.py" --rows "$D/data/rows.csv" --queries "$D/social/queries.json" --run "$RUN" --out outputs/social
```

Use `--families logistic mlp tcn transformer neuro` and omit `--seeds` to run all five families and the three registered seeds for one modality. Repeat for `eeg`, `fmri` and `fusion`. The released runs used MPS. Numerical results can vary with the device. The fit registry and validation history are in the dataset's `benchmarks/decoder-comparison/training/` directory.
