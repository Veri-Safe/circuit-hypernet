# Signed hidden-state features

After training the Base and extracting the atomic training circuits, run from the checkout root

```shell
python experiments/run.py experiments/lean/analysis/hidden/prepare_hidden397.py --run-dir /absolute/path/to/run
```

The script replays Base-generated responses and pools context and prediction positions independently at each of eight blocks. It fits the [projection](hidden397.py) on 4,096 atomic training examples per family in event-key order. It centers 32,768 coordinates, normalizes by the RMS of each layer and segment, fits 397 signed PCA components, and matches the training circuit RMS.

The projection is saved once in `data/hidden_projection.pt`. Atomic, composition, validation, and suite JSONL files each receive a `.hidden.pt` tensor in input order. To transform additional inputs with the frozen projection, pass one or more `--input /absolute/path/to/file.jsonl` arguments. Use a fresh run directory whenever the Base, tokenizer or atomic data change. Keep the signed vectors intact during training and evaluation.
