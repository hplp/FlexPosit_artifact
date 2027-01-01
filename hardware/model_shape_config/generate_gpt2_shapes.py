#!/usr/bin/env python3
"""Generate the GPT-2 shape files. Conv1D weights are (Cin, Cout); shapes are saved as [Cout, Cin]."""
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))


def gpt2_layers(n_layer, d, vocab):
    layers = {}
    for i in range(n_layer):
        block = f"transformer.h.{i}"
        layers[f"{block}.attn.c_attn"] = [3 * d, d]
        layers[f"{block}.attn.c_proj"] = [d, d]
        layers[f"{block}.mlp.c_fc"] = [4 * d, d]
        layers[f"{block}.mlp.c_proj"] = [d, 4 * d]
    layers["lm_head"] = [vocab, d]
    return layers


def main():
    for name in ("gpt2_large", "gpt2_xl"):
        path = os.path.join(HERE, f"{name}.pickle")
        with open(path, "rb") as f:
            config, _ = pickle.load(f)
        layers = gpt2_layers(config["n_layer"], config["n_embd"], config["vocab_size"])
        with open(path, "wb") as f:
            pickle.dump((config, layers), f, protocol=4)
        print(f"[written] {path}: {len(layers)} weight matrices")


if __name__ == "__main__":
    main()
