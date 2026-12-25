"""Shared TTFT adaptation and adapter reset operations."""
from __future__ import annotations

import math

import torch


def cosine_schedule(step: int, total: int, warmup_ratio: float) -> float:
    warmup = math.ceil(total * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def event_tensors(row, event_index: int, *, device: torch.device):
    event = row.events[int(event_index)]
    input_ids = torch.tensor(row.input_ids[: event.response_end], device=device, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor(event.labels, device=device, dtype=torch.long).unsqueeze(0)
    return input_ids, attention_mask, labels


def adapt_row(model, row, *, device: torch.device) -> dict:
    from s2_hypernet.nvarc_pg.objective import causal_loss_sum

    total_tokens = row.supervised_token_count
    if total_tokens <= 0:
        raise ValueError("Empty TTFT supervision")
    total_loss = 0.0
    for event in row.events:
        input_ids, attention_mask, labels = event_tensors(row, event.event_index, device=device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        loss_sum, count = causal_loss_sum(outputs.logits, labels)
        if int(count.detach()) != event.response_token_count:
            raise ValueError("SFT TTFT assistant mask/token count changed")
        scaled = loss_sum / total_tokens
        if not bool(torch.isfinite(scaled)):
            raise FloatingPointError("Non-finite SFT TTFT loss")
        scaled.backward()
        total_loss += float(scaled.detach())
    return {"loss": total_loss, "tokens": total_tokens, "events": len(row.events)}


def reset_lora(model, initial_state: dict[str, torch.Tensor]) -> None:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(
        model,
        {key: value.clone() for key, value in initial_state.items()},
        adapter_name="default",
    )
    model.zero_grad(set_to_none=True)


def lora_delta_l2(model, initial_state: dict[str, torch.Tensor]) -> float:
    from peft import get_peft_model_state_dict

    current = get_peft_model_state_dict(model, adapter_name="default")
    square = 0.0
    for key, before in initial_state.items():
        after = current[key].detach().float().cpu()
        square += float((after - before.float()).square().sum())
    return square**0.5
