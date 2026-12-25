"""Exercise circuit extraction without downloading or training a full model."""

import torch
import pytest

from s5_lean_circuit.circuit import prepare
from s5_lean_circuit.circuit.transcoder import RectangularReLUTranscoder, canonicalize_transcoder
from s5_lean_circuit.train import build_model, recipe


class ShortTokenizer:
    def encode(self, query):
        return [12, 13, 14]

    def decode(self, tokens):
        return "no goals" if len(tokens) >= 5 else "query"


def test_graph_and_alignment(tmp_path, monkeypatch):
    config = recipe("Base", "base", smoke=True)["model"]
    config.update(n_layer=8, vocab_size=64, flash=True)
    model = build_model(config).requires_grad_(False).eval()
    model.extractor_id = "0" * 64
    bank = []
    monkeypatch.setattr(prepare, "WIDTH", 128)
    for layer in range(8):
        tc = RectangularReLUTranscoder(40, 32, prepare.WIDTH)
        tc.reset_parameters(seed=layer)
        normalized, _ = canonicalize_transcoder(tc)
        bank.append(normalized.requires_grad_(False).eval())
    monkeypatch.setattr(prepare, "load_extractors", lambda *_: (model, ShortTokenizer(), tuple(bank)))
    monkeypatch.setattr(prepare, "extractor_id", lambda *_: model.extractor_id)
    source = tmp_path / "prompts.jsonl"
    source.write_text('{"query":"a","seed":3}\n{"query":"a","seed":4}\n', encoding="utf-8")
    for rank in (1, 0):
        prepare.vectors(tmp_path, source, "cpu", workers=2, rank=rank, chunk_size=1)
    prepare.vectors(tmp_path, source, "cpu", merge=True, chunk_size=1)
    prepare.verify_vectors(source, tmp_path)
    output = torch.load(source.with_suffix(".vectors.pt"), weights_only=True)
    assert output.shape == (2, 397)
    torch.testing.assert_close(output[0], output[1])
    source.write_text('{"query":"changed"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Stale features"):
        prepare.verify_vectors(source, tmp_path)



@pytest.fixture(autouse=True)
def small_cpu_run():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        try:
            yield
        finally:
            torch.set_num_threads(original_threads)


def test_fit_bank_from_generated_traces(tmp_path, monkeypatch):
    config = recipe("Base", "base", smoke=True)["model"]
    config.update(n_layer=8, vocab_size=64, flash=True)
    model = build_model(config).requires_grad_(False).eval()
    monkeypatch.setattr(prepare, "WIDTH", 128)
    monkeypatch.setattr(prepare, "TOKENS", 5)
    monkeypatch.setattr(prepare, "base", lambda *_: (model, ShortTokenizer()))
    stream = prepare.balanced_trace_stream_batched

    def tiny_stream(*args, **kwargs):
        kwargs.update(generation_batch_size=1, generation_pool_size=1)
        yield from stream(*args, **kwargs)

    monkeypatch.setattr(prepare, "balanced_trace_stream_batched", tiny_stream)
    fit = prepare.train_transcoder_layer

    def tiny_fit(*args, **kwargs):
        return fit(*args, effective_tokens=4, microbatch_tokens=2, **kwargs)

    monkeypatch.setattr(prepare, "train_transcoder_layer", tiny_fit)
    path = prepare.checkpoint_path(tmp_path, "Base", "base")
    path.parent.mkdir(parents=True)
    torch.save(model.state_dict(), path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/tokenizer.model").write_bytes(b"toy")
    device = torch.device("cpu")
    prepare.traces(tmp_path, device)
    prepare.train_bank(tmp_path, device, None)
    _, _, bank = prepare.load_extractors(tmp_path, device)
    assert len(bank) == 8
    for layer in bank:
        torch.testing.assert_close(layer.W_dec.norm(dim=1), torch.ones(128))
    (tmp_path / "data/tokenizer.model").write_bytes(b"different")
    with pytest.raises(ValueError, match="current run"):
        prepare.load_extractors(tmp_path, device)


def test_hidden_is_tied_to_input_and_projection(tmp_path):
    from s5_lean_circuit.generate import digest
    from s5_lean_circuit.hypernet.hidden397 import projection_inputs, verify_hidden

    data = tmp_path / "data"
    data.mkdir()
    base = prepare.checkpoint_path(tmp_path, "Base", "base")
    base.parent.mkdir(parents=True)
    base.write_bytes(b"new base")
    rows = data / "atomic.jsonl"
    projection = data / "hidden_projection.pt"
    output = data / "atomic.hidden.pt"
    for source in (rows, projection, output, data / "tokenizer.model", data / "atomic.vectors.pt"):
        source.write_text(source.name, encoding="utf-8")
    prepare.atomic_save(projection.with_suffix(".json"),
                        dict(inputs=projection_inputs(tmp_path), projection=digest(projection)))
    prepare.atomic_save(rows.with_suffix(".hidden.json"),
                        dict(rows=digest(rows), features=digest(output), projection=digest(projection)))
    verify_hidden(rows, tmp_path)
    base.write_bytes(b"other base")
    with pytest.raises(ValueError, match="training inputs"):
        verify_hidden(rows, tmp_path)
