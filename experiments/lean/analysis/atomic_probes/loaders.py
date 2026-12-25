"""Load the requested frozen encoder from a local run."""

from s5_lean_circuit.train import load_model


def load_route(route, device, run_dir):
    if route == "base_query2048":
        return load_model(run_dir, "Base", "base", "", device), {"method": "Base", "stage": "base"}
    method = "Query-only" if route == "query_only_hn1024" else "C-HyperNet"
    model = load_model(run_dir, method, "atomic", "", device)
    encoder = model.circuit_encoder if route == "circuit1024" else model.query_encoder
    model.close()
    return encoder, {"method": method, "stage": "atomic"}
