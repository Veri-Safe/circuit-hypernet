"""Fit a fixed attention head and score atomic rankings on clean composition prompts."""
from __future__ import annotations

from collections import Counter, defaultdict
import re
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .core import TokenAttentionProbe, corrected_labels, ranking_metrics
from .encoders import FrozenEncoder
TASKS = ('S_and', 'S_or_l', 'S_or_r', 'S_id')
FAMILIES = ('T_and_or', 'T_or_and', 'T_and_or_and', 'T_nested_and', 'T_nested_or')
ROUTES = ('base_query2048', 'circuit1024', 'hn_query1024', 'query_only_hn1024')



def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def load_tensor(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def load_config(path):
    cfg = read(path)
    if cfg['format_version'] != 1 or tuple(cfg['routes']) != ROUTES:
        raise ValueError('Unexpected four-way configuration')
    train = cfg['training']
    required = {'rows': 1200000, 'rows_per_atomic_task': 300000, 'epochs': 1,
                'selection': 'fixed_final_step', 'query_treatment': 'original',
                'loss': 'mse_one_hot', 'optimizer': 'AdamW', 'encoder_updates': 0,
                'evaluation_before_freeze': False, 'shuffle': True}
    for key, value in required.items():
        if train.get(key) != value:
            raise ValueError('This frozen protocol requires training.' + key + '=' + str(value))
    if not 0 < train['encoder_batch_size'] <= train['batch_size']:
        raise ValueError('Invalid encoder microbatch size')
    if cfg['evaluation']['rows_per_family'] != 500 or cfg['evaluation']['composition_rows'] != 2500:
        raise ValueError('Only the approved complete five-by-500 composition bank is allowed')
    if cfg['labels']['rule'] != 'target_and_plus_proof_or_v2':
        raise ValueError('Corrected And labels required')
    return cfg


def select_batch(bank, indices, route):
    keys = ('vectors',) if route == 'circuit1024' else ('query_ids', 'query_lengths')
    return {key: bank[key][indices] for key in keys}


def make_head(cfg, width, device):
    torch.manual_seed(cfg['training']['seed'])
    spec = cfg['probe']
    return TokenAttentionProbe(native_width=width, common_width=spec['common_width'],
                               probe_width=spec['probe_width'], hidden_width=spec['hidden_width'],
                               num_classes=spec['num_classes']).to(device)


def train_head(encoder, head, bank, cfg, log):
    opt = cfg['training']
    optimizer = torch.optim.AdamW(head.parameters(), lr=opt['learning_rate'], weight_decay=opt['weight_decay'])
    generator = torch.Generator(device='cpu').manual_seed(opt['seed'])
    head.train()
    n, steps = opt['rows'], 0
    start = time.monotonic()
    with (log / 'training.jsonl').open('x', encoding='utf-8') as stream:
        for epoch in range(opt['epochs']):
            order = torch.randperm(n, generator=generator)
            for begin in range(0, n, opt['batch_size']):
                indices = order[begin:begin + opt['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                loss_value = 0.0
                for offset in range(0, len(indices), opt['encoder_batch_size']):
                    micro = indices[offset:offset + opt['encoder_batch_size']]
                    hidden, mask = encoder.encode(select_batch(bank, micro, encoder.route))
                    scores = head(hidden, mask)
                    labels = F.one_hot(bank['task_ids'][micro].long(), 4).to(device=scores.device, dtype=scores.dtype)
                    loss = F.mse_loss(scores, labels) * len(micro) / len(indices)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    loss.backward()
                    loss_value += float(loss.detach())
                if any(p.grad is not None for p in encoder.model.parameters()):
                    raise ValueError('Frozen encoder received gradients')
                optimizer.step()
                steps += 1
                if steps % 100 == 0 or begin + len(indices) == n:
                    record = {'step': steps, 'epoch': epoch + 1, 'rows': begin + len(indices),
                              'loss': loss_value, 'seconds': time.monotonic() - start}
                    stream.write(json.dumps(record) + '\n'); stream.flush()
                    print(json.dumps(record), flush=True)
    if steps != opt['epochs'] * math.ceil(n / opt['batch_size']):
        raise ValueError('Training budget was not completed')
    return steps


def predict(encoder, head, bank, batch_size):
    n = len(next(iter(bank.values())))
    values = []
    with torch.no_grad():
        for begin in range(0, n, batch_size):
            indices = torch.arange(begin, min(begin + batch_size, n))
            hidden, mask = encoder.encode(select_batch(bank, indices, encoder.route))
            values.append(head(hidden, mask).double().cpu())
    scores = torch.cat(values)
    if tuple(scores.shape) != (n, 4) or not torch.isfinite(scores).all():
        raise ValueError('Invalid predictions')
    return scores


def aggregate(records):
    grouped = defaultdict(list)
    for row in records:
        for task in (row['task_type'], 'ALL'):
            grouped[row['domain'], row['condition'], row['method'], row['probe'], task].append(row)
    result = []
    for key, group in grouped.items():
        scored = [r for r in group if r['status'] == 'scored']
        result.append(dict(zip(('domain', 'condition', 'method', 'probe', 'task_type'), key)) |
                      {'total': len(group), 'n': len(scored), 'correct': sum(r['success'] for r in scored),
                       'pct': 100 * sum(r['success'] for r in scored) / len(scored) if scored else None,
                       'auc': sum(r['auc'] for r in scored) / len(scored) if scored else None})
    return result


def score_route(route, scores, records, log):
    if Counter(r["task_type"] for r in records) != {t: 500 for t in FAMILIES}:
        raise ValueError("Expected the complete five-by-500 probe set")
    if len({r["event_key"] for r in records}) != len(records) or scores.shape != (len(records), 4):
        raise ValueError("Duplicate question or misaligned probe scores")
    result = []
    for question, values in zip(records, scores.tolist(), strict=True):
        labels = corrected_labels(question["parent_query"], question["labels"])
        result.append({"domain": "composition", "condition": "clean_no_identity",
                       "method": "token_attention", "probe": route,
                       "task_type": question["task_type"], "event_key": question["event_key"],
                       "bank_index": question["bank_index"], "branch": question["branch"],
                       "labels": labels, "scores": values, **ranking_metrics(values, labels, range(3))})
    groups = defaultdict(list)
    for row in result:
        groups[row['domain'], row['condition'], row['method'], row['task_type']].append(row)
    detail = log / 'per_question'; detail.mkdir()
    for key, group in groups.items():
        path = detail / ('__'.join(key) + '.jsonl')
        with path.open('x', encoding='utf-8') as stream:
            for row in group:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        if path.stat().st_size >= 5000000:
            raise ValueError('Split log size limit exceeded')
    return aggregate(result)



def clean_query(query):
    """Eliminate only distractor premises and variables using goal text."""
    lines = query.splitlines()
    if lines[0] != "state_0:" or not lines[-1].startswith("⊢ "):
        raise ValueError("Expected a single Lean goal")
    needed = set(re.findall(r"\w+", lines[-1][2:]))
    keep, removed = [lines[0]], [0, 0]
    for line in lines[1:-1]:
        names, kind = line.split(" : ")
        if kind == "Prop":
            used = [x for x in names.split() if x in needed]
            removed[0] += len(names.split()) - len(used)
            if used:
                keep.append(" ".join(used) + " : Prop")
        elif kind in needed:
            keep.append(line)
        else:
            removed[1] += 1
    if removed != [2, 2]:
        raise ValueError("Expected two distractors and their declarations")
    return "\n".join(keep + [lines[-1]])


def prepare(data):
    questions = [r for r in rows(data / "suites/42_1.jsonl") if r['task'] in FAMILIES]
    if Counter(r["task"] for r in questions) != {t: 500 for t in FAMILIES}:
        raise ValueError("Expected 500 rows per composition family")
    path = data / "probe.jsonl"
    if path.with_suffix(".vectors.pt").exists():
        raise FileExistsError("Remove the previous probe vectors before rebuilding inputs")
    with path.open("w", encoding="utf-8") as stream:
        for r in questions:
            stream.write(json.dumps(dict(r, query=clean_query(r["query"]), parent_query=r["query"]),
                                    ensure_ascii=False) + "\n")
    print(path.resolve())


def input_bank(path, tokenizer, n, route, training):
    bank = {}
    if route == "circuit1024":
        bank["vectors"] = load_tensor(path.with_suffix(".vectors.pt"))
        if bank["vectors"].shape != (n, 397):
            raise ValueError("Expected one circuit vector per row")
    else:
        bank["query_ids"] = torch.zeros((n, 128), dtype=torch.long)
        bank["query_lengths"] = torch.zeros(n, dtype=torch.long)
    records, counts = [], Counter()
    if training:
        bank["task_ids"] = torch.empty(n, dtype=torch.long)
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            task = row["task"]
            counts[task] += 1
            if i >= n:
                raise ValueError("Too many examples")
            if training:
                bank["task_ids"][i] = TASKS.index(task)
            else:
                if clean_query(row["parent_query"]) != row["query"]:
                    raise ValueError("Probe prompt does not match its source")
                labels = [int(op in row["response"]) for op in ("And.intro", "Or.inl", "Or.inr")]
                records.append(dict(task_type=task, event_key=f"{task}:{row['seed']}", bank_index=i,
                                    parent_query=row["parent_query"], labels=labels + [0], branch=row.get("branch")))
            if "query_ids" in bank:
                ids = tokenizer.encode(row["query"])
                if len(ids) > bank["query_ids"].shape[1]:
                    raise ValueError("Query exceeds context length")
                bank["query_ids"][i, :len(ids)] = torch.tensor(ids)
                bank["query_lengths"][i] = len(ids)
    tasks = TASKS if training else FAMILIES
    if counts != {task: n // len(tasks) for task in tasks}:
        raise ValueError("Missing or unbalanced data")
    return bank, records


def fit_and_score(cfg, route, run_dir, device):
    from sentencepiece import SentencePieceProcessor
    data = run_dir / "data"
    output = run_dir / "analysis" / "probe" / route
    tokenizer = SentencePieceProcessor(model_file=str(data / "tokenizer.model"))
    if route == "circuit1024":
        from s5_lean_circuit.circuit.prepare import verify_vectors
        for name in ("atomic.jsonl", "probe.jsonl"):
            verify_vectors(data / name, run_dir)
    train, _ = input_bank(data / "atomic.jsonl", tokenizer, cfg["training"]["rows"], route, True)
    test, records = input_bank(data / "probe.jsonl", tokenizer, cfg["evaluation"]["composition_rows"], route, False)
    encoder = FrozenEncoder(route, device, run_dir=run_dir)
    head = make_head(cfg, encoder.width, device)
    output.mkdir(parents=True, exist_ok=True)
    train_head(encoder, head, train, cfg, output)
    torch.save(head.state_dict(), output / "head.pt")
    scores = predict(encoder, head.eval(), test, cfg["training"]["encoder_batch_size"])
    report = score_route(route, scores, records, output)
    save(output / "summary.json", report)
    print(json.dumps(report, indent=2))
