# Circuit features

Train the [Base](../training/README.md) and generate the data first. The following commands use only the current run directory.

```sh
python experiments/run.py experiments/lean/circuits/prepare.py traces
python experiments/run.py experiments/lean/circuits/prepare.py transcoders
python experiments/run.py experiments/lean/circuits/prepare.py vectors
```

The first stage collects Base-generated trajectories with equal token quotas for all nine task families. The second trains a transcoder at each layer. To process one layer, pass `--layer` with an index from 0 to 7. The [recipe](prepare.py) specifies the progress fraction used for each layer and normalizes the decoder rows before graph extraction.

The last stage generates a first response from each query, builds an attribution graph and applies the [397-dimensional descriptor](descriptor_v2_397.py) and fixed log transform. The extractor reads no reference answer. It writes a `.vectors.pt` tensor in input order and a `.vectors.json` receipt alongside each JSONL file. Training checks that the source data, model, tokenizer, transcoder bank and vector file still match.

To process a separate input file, pass `--input` followed by its absolute path. For parallel processing, run the same command once per rank with `--workers N --rank I` for `I` from 0 to `N-1`. Then run once with `--merge` and the same input. Each rank handles disjoint chunks. Reruns reuse completed chunks for identical inputs.
