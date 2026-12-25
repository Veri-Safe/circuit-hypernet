# ARC-AGI-1 grid reasoning

The original backbone is Qwen3-4B trained on RE-ARC. Query-only generates a rank-16 LoRA from prompt hidden states. C-HyperNet also reads a [59-dimensional circuit vector](circuits/vector59.py). We apply the adapter directly or use it to initialize test-time fine-tuning (TTFT).

## Evaluation

[Table 4](../../blog/Circuit-HyperNet.pdf) reports task-mean exact@2 on all **400 public validation tasks** (419 test inputs). An input scores one if either selected grid matches the target shape and every cell. Average over the inputs within each task, then over tasks. This split also informed checkpoint and learning-rate selection.

Each full evaluation writes a `metrics.json` file. From the repository root, pass one or more of your files to the [score checker](verify.py). It checks task and input counts, compares task IDs across runs and recomputes exact@2 from the per-task scores. It also checks the number of voting views when supplied.

## Parameters

- **Direct inference.** Query-only and C-HyperNet use identical training data and update budgets. Direct SFT uses a different budget.
- **[TTFT](test_time_finetuning/warmstart.py)** uses one rank-256 rsLoRA per task and 128 augmented examples. Both generated initializations use the first test input's canonical view. Standard and Query-only use a peak learning rate of 2e-5. For C-HyperNet, we selected 2.5e-5 after comparing learning rates on the public validation set.
- **[Decoding](direct_inference/configs)** uses constrained greedy generation for 16 transformed views and one canonical pass per input (7,123 views). Only the 16 inverted predictions vote. Ties are broken by mean normalized log probability, then grid serialization.

[Model and training parameters](parameters.json) · [Generator configuration](training/generator/configs/s0.yaml) · [Original-backbone TTFT runner](test_time_finetuning/run_base_step130_ttft_lr2e5_job.py)

## Reproduction

Run the Bash commands from the repository root on Linux. [The launcher](../run.py) places files in a separate workspace. Paths in the commands refer to that workspace unless they start with `experiments/`. Keep a workspace at one location throughout a run.

### Inputs

- Place the public ARC-AGI-1 evaluation challenges and solutions in `datasets/arc_agi_1/evaluation/` as `arc-agi_evaluation_challenges.json` and `arc-agi_evaluation_solutions.json`. Only scoring uses the solutions.
- Prepare the [NVARC](https://github.com/1ytic/NVARC) grids-v15 RE-ARC training split and validation split in Hugging Face `save_to_disk` format. Both need `puzzle_name` and `messages` columns. Keep the upstream row order. Set `ARC_VALIDATION` to the path of the original 720-row validation split. The commands below remove puzzles that overlap public evaluation. Use NVARC's reduced Qwen3-4B Thinking model with the 16-token tokenizer and `nvarc_16t_token_mapping.json` under `base_models/qwen/Qwen3-4B-Thinking-2507-16t`.
- Install NeMo RL for backbone training. Install TransformerLens and the CodeCircuit dependencies for extraction, with the CodeCircuit checkout under `ref_repos/CodeCircuit`. Put the native Qwen3-4B and mwhanna/qwen3-4b-transcoders exports under the [configured model paths](circuits/configs/rearc8_union_fast128_v1.yaml).
- For TTFT, put the [NVARC notebook](https://github.com/1ytic/NVARC/blob/846d0198efa752534594e321fc3289fc0a06c657/ARC-AGI1/002_ivan_arc1.ipynb) under `ref_repo/NVARC/ARC-AGI1/002_ivan_arc1.ipynb`. Use the linked revision. The support builder checks the upstream preprocessing code before using it.

### Build the training data and backbone

```bash
set -euo pipefail
arc=experiments/arc_agi_1
ws="$PWD/.circuit-workspace"
run_arc() { local script="$1"; shift; python experiments/run.py --workspace "$ws" "$arc/$script" "$@"; }
src=datasets/nvarc/augmented/grids_v15/rearc
data=datasets/nvarc/derived
val="$data/arc1_clean_sft_v1/arc1_safe_validation"
pg="$data/rearc8_pg_s24_excl_base_s42_v1"
tok=base_models/qwen/Qwen3-4B-Thinking-2507-16t
base=outputs/nvarc/qwen3_4b_sft/rearc_scale_coord/rearc_scale
run_arc direct_inference/base/build_arc1_clean_validation.py \
  --source-dataset "$ARC_VALIDATION" --training-dataset "$src" \
  --arc1-challenges datasets/arc_agi_1/evaluation/arc-agi_evaluation_challenges.json \
  --output-dataset "$val" --manifest "$data/arc1_clean_sft_v1/manifest.json"
run_arc training/base/build_rearc_scale_family.py --source "$src" --output-root "$data/rearc_scale_s42"
run_arc training/generator/build_rearc8_pg_split.py --source "$src" \
  --base-indices "$data/rearc_scale_s42/indices/rearc8.npy" --output-root "$pg"
run_arc circuits/build_nvarc_rearc8_union_fast128.py

export NVARC_TRAIN_SEED=42 NVARC_STEPS_PER_EPOCH=13 NVARC_CHECKPOINT_PERIOD=26
export NVARC_MAX_STEPS=650 NVARC_WARMUP_STEPS=4 NVARC_RUN_NAME=rearc8
export NVARC_MODEL_DIR="$ws/$tok" NVARC_SCALE_DATASET_PATH="$ws/$data/rearc_scale_s42/hf/rearc8"
export NVARC_VAL_DATASET_PATH="$ws/$val" NVARC_CHECKPOINT_DIR="$ws/$base/checkpoints"
export NVARC_NEMO_LOG_DIR="$ws/$base/logs"
run_arc training/base/run_rearc_scale_sft.py \
  --config "$arc/training/base/configs/sft_mg_arc1_rearc_scale_50ep.yaml" \
  --rows-per-puzzle 8 --training-seed 42 --schedule-manifest "$base/schedule.json" \
  --stop-after-step 130
```

Export the resulting model with NeMo RL's Hugging Face converter to `"$ws/$base/hf/r8_s42/step_130-hf"`. Use a sharded safetensors export with `config.json` and `model.safetensors.index.json`. Bind those weights and the tokenizer before proceeding. The binding is local and rejects subsequent changes to either input.

```bash
ARC_BASE_SHA256=$(python "$arc/bind_inputs.py" --workspace "$ws")
export ARC_BASE_SHA256
```

For the optional Direct SFT baseline, use the same exported backbone. The validation and training data remain separate.

```bash
get_pg() { python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["training_schedule"]["schedule_sha256"] if sys.argv[2]=="schedule" else d["output_row_semantic_sha256"])' "$ws/$pg/manifest.json" "$1"; }
torchrun --standalone experiments/run.py "$arc/training/base/train_rearc8_s42_to_s24_fullft_ddp.py" \
  --config "$arc/training/base/configs/sft_hf_ddp_rearc8_s42_to_s24_skip_b1_lr1e5_6ep.yaml" \
  --model "$base/hf/r8_s42/step_130-hf" --tokenizer "$tok" --train-dataset "$pg/hf/train" \
  --validation-dataset "$val" --output-root "$base/direct" --log-root "$base/direct/logs" \
  --schedule-manifest "$base/direct/schedule.json" --stop-after-step 65 \
  --expected-full-schedule-sha256 "$(get_pg schedule)" \
  --expected-dataset-semantic-sha256 "$(get_pg data)"
```

### Train transcoders and extract circuit vectors

The union split has 240 training shards. Each training or validation trace is generated once with the frozen backbone. Then evaluate each layer's saved candidates on validation traces before selecting the export.

```bash
a="$arc/circuits/configs/rearc8_union_fast128_v1.yaml"
tc=circuits/transcoders
out=outputs/nvarc/circuit_stage_a/rearc8_union_fast128/transcoders
for split in train validation; do
  n=1
  if [ "$split" = train ]; then n=240; fi
  for ((i=0; i<n; i++)); do
    run_arc "$tc/prepare_nvarc_traces.py" --config "$a" --split "$split" --shard_id "$i" --num_shards "$n"
  done
  run_arc "$tc/finalize_nvarc_traces.py" --config "$a" --split "$split"
done
for ((layer=0; layer<36; layer++)); do
  for pair in "union_lr5e6 5e-6" "union_lr1e5 1e-5" "union_lr2e5 2e-5"; do
    read -r id rate <<< "$pair"
    folder="$out/runs/$id/$(printf 'layer_%02d' "$layer")"
    run_arc "$tc/train_nvarc_transcoder.py" --config "$a" --layer "$layer" --run_id "$id" --learning_rate "$rate"
    for p in $(seq -f 'p%03g' 0 10 100); do
      run_arc "$tc/validate_nvarc_transcoder.py" --config "$a" --layer "$layer" \
        --snapshot "$folder/candidates/$p" --output_dir "$folder/validation/$p"
    done
    run_arc "$tc/select_nvarc_transcoder.py" --validation_root "$folder/validation" --output "$folder/selection.json"
  done
done
run_arc "$tc/finalize_nvarc_rearc8_union_fast128.py" --config "$a" --profile_output_root "$out"
```

Set `ARC_BUFFER_LIMIT` to a positive byte limit for temporary dense attribution buffers. The preflight checks the model, tokenizer and complete transcoder bank and loads the bridge. Use a fresh output directory for each extraction. The worker replaces intermediate payloads with validated artifacts. Pass the saved effective policy to finalization.

```bash
for spec in "seed24_exclusive training_circuits" "public_eval eval_circuits"; do
  read -r name sub <<< "$spec"
  tag=rearc8_s42_step130_$name
  cfg="$arc/circuits/configs/${tag}_stage_b_v1.yaml"
  bank=outputs/nvarc/circuit_stage_b/$tag
  payload="$bank/$sub/payload"
  final="$bank/$sub/final"
  run_arc circuits/validate_nvarc_circuit_preflight.py --config "$cfg" --load_bridge \
    --output "$bank/preflight.json" --write-policy "$bank/policy.json" --materialization-limit "$ARC_BUFFER_LIMIT"
  run_arc circuits/prepare_nvarc_circuit_catalog.py --config "$cfg" --output "$bank/catalog"
  run_arc circuits/generate_nvarc_circuit_targets.py --config "$cfg" --catalog "$bank/catalog" \
    --worker_index 0 --num_workers 1 --batch_size 8
  run_arc circuits/extract_nvarc_circuit_payload_worker.py --config "$cfg" --catalog "$bank/catalog" \
    --policy "$bank/policy.json" --generations_root "$bank/generations" --worker_index 0 --num_workers 1 \
    --output_root "$payload" --final_root "$final" --materialize_final_artifacts
  policies=("$ws/$payload"/policies/*.json)
  test "${#policies[@]}" -eq 1
  run_arc circuits/finalize_nvarc_circuit_artifacts.py --config "$cfg" --catalog "$bank/catalog" \
    --policy "${policies[0]}" --final_root "$final"
done
```

### Train and evaluate both generators

Both runs use the same row ordering and joins. The [Query-only generator](adapters/pg_core.py) calls the prompt trunk directly and has no trainable circuit branch. The evaluator computes full exact@2 and the exporter creates fresh rank-16 factors and support-row checksums for TTFT.

```bash
banks="$ws/outputs/nvarc/circuit_stage_b"
train="$banks/rearc8_s42_step130_seed24_exclusive/training_circuits/final"
eval_bank="$banks/rearc8_s42_step130_public_eval/eval_circuits/final"
export S4_TRAIN_ROOT_SHA256=$(sha256sum < "$train/root_manifest.json" | cut -d' ' -f1)
export S4_EVAL_ROOT_SHA256=$(sha256sum < "$eval_bank/root_manifest.json" | cut -d' ' -f1)
export NVARC_ATTENTION_IMPLEMENTATION=sdpa
run=outputs/nvarc/circuit_stage_c/r1_rearc8_step130
for pair in "s0 selected_generator" "query_only query_only"; do
  read -r config name <<< "$pair"
  cfg="$arc/training/generator/configs/$config.yaml"
  tj="$run/manifests/train_join_v1.safetensors"
  ej="$run/manifests/eval_join_v1.safetensors"
  if [ "$config" = s0 ]; then
    run_arc training/generator/prepare_fresh_init.py --config "$cfg"
    run_arc training/generator/build_batch_manifest.py --config "$cfg"
    run_arc training/generator/build_join_index.py --config "$cfg" --output "$tj"
    run_arc direct_inference/build_eval_join_index.py --config "$cfg" --output "$ej"
  fi
  torchrun --standalone experiments/run.py "$arc/training/generator/train.py" \
    --config "$cfg" --join "$tj" --log-dir "$run/$name/logs" --stop-after-step 300
  options=(--config "$cfg" --checkpoint "$run/$name/train/checkpoints/step_00000300" \
    --train-join "$tj" --eval-join "$ej")
  torchrun --standalone experiments/run.py "$arc/direct_inference/evaluate.py" \
    "${options[@]}" --mode matched --validation-scope full --output "$run/$name/eval"
  python "$arc/verify.py" "$ws/$run/$name/eval/metrics.json"
  run_arc test_time_finetuning/export_initializers.py "${options[@]}"
done
```

### TTFT

Use the same backbone and 128 updates per task for all three initializations. The runner defaults to 2e-5. Set `ARC_CIRCUIT_TTFT_LR` to 2.5e-5 for the C-HyperNet run in Table 4.

```bash
for init in standard query_only; do
  run_arc test_time_finetuning/run_base_step130_ttft_lr2e5_job.py \
    --profile "$arc/test_time_finetuning/configs/original.json" --initialization "$init"
done
ARC_CIRCUIT_TTFT_LR=2.5e-5 run_arc test_time_finetuning/run_base_step130_ttft_lr2e5_job.py \
  --profile "$arc/test_time_finetuning/configs/original.json" --initialization circuit
```

Components derived from HY-WU carry the [Tencent Hunyuan Community License Agreement](licenses/HY-WU/LICENSE) and [notice](licenses/HY-WU/Notice.txt).
