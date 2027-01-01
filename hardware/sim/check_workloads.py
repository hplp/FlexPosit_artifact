#!/usr/bin/env python3
"""Check model shapes, op/MAC counts and, with --logs DIR, simulator logs."""
import argparse
import ast
import glob
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pe_array import PE_Array  # noqa: E402

# family, blocks, hidden, ffn, heads, kv_heads, vocab
ARCH = {
    "gpt2-large":                       ("gpt2",  36, 1280,  5120, 20, 20,  50257),
    "gpt2-xl":                          ("gpt2",  48, 1600,  6400, 25, 25,  50257),
    "microsoft/phi-2":                  ("mlp2",  32, 2560, 10240, 32, 32,  51200),
    "facebook/opt-2.7b":                ("mlp2",  32, 2560, 10240, 32, 32,  50272),
    "meta-llama/Llama-2-7b-hf":         ("gated", 32, 4096, 11008, 32, 32,  32000),
    "Qwen/Qwen2.5-7B":                  ("gated", 28, 3584, 18944, 28,  4, 152064),
    "mistralai/Mistral-7B-v0.1":        ("gated", 32, 4096, 14336, 32,  8,  32000),
    "deepseek-ai/deepseek-llm-7b-base": ("gated", 30, 4096, 11008, 32, 32, 102400),
    "Qwen/Qwen2.5-14B":                 ("gated", 48, 5120, 13824, 40,  8, 152064),
}


def expected_shapes(model):
    family, blocks, d, ffn, heads, kv_heads, vocab = ARCH[model]
    kv = d // heads * kv_heads
    if family == "gpt2":
        block = [(3 * d, d), (d, d), (ffn, d), (d, ffn)]
    else:
        block = [(d, d), (kv, d), (kv, d), (d, d), (ffn, d), (d, ffn)]
        if family == "gated":
            block.append((ffn, d))
    shapes = Counter({s: n * blocks for s, n in Counter(block).items()})
    shapes[(vocab, d)] += 1
    return shapes


def logged_macs(pe):
    return sum(int(pe.weight_dim[n][0]) * int(pe.weight_dim[n][1]) * int(pe.output_dim[n][0])
               for n in pe.layer_name_list)


class ShapesOnly(PE_Array):
    def _init_mem(self):
        pass


def load(model, batch=1, context=256):
    return ShapesOnly(model, pe_energy=1, pe_array_dim=[1, 1], is_generation=True,
                      batch_size=batch, context_length=context)


def is_kv(name):
    return name.endswith((".attn_qk", ".attn_v"))


def expected_counts(model, batch=1, context=256):
    _, blocks, d, _, heads, _, _ = ARCH[model]
    shapes = expected_shapes(model)
    weight_macs = batch * sum(cout * cin * n for (cout, cin), n in shapes.items())
    kv_macs = blocks * (batch * d * heads * batch + heads * batch * context * batch)
    return sum(shapes.values()) + 2 * blocks, weight_macs + kv_macs


def total_ops_list(path):
    with open(path) as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "total_ops_list":
            return eval(compile(ast.Expression(node.value), path, "eval"), {"__builtins__": {}})
    return {}


def check_logs(log_dir):
    errors = []
    paths = sorted(glob.glob(os.path.join(log_dir, "*.log")))
    if not paths:
        return [f"no *.log files in {log_dir}"]
    for path in paths:
        name = os.path.basename(path)
        tag = re.match(r"B(\d+)_L(\d+)_", name)
        workload = (int(tag[1]), int(tag[2])) if tag else (1, 256)
        with open(path) as f:
            text = f.read()
        found = re.findall(r"^\[\d+/\d+\] Model: (\S+)", text, re.M)
        if found != list(ARCH):
            errors.append(f"{name}: models are {found}, expected {list(ARCH)}")
            continue
        # Not every script prints both fields.
        for label, i in (("Total Layers", 0), ("Total MACs", 1)):
            values = [int(v.replace(",", "")) for v in re.findall(label + r":\s+([\d,]+)", text)]
            if values and len(values) != len(ARCH):
                errors.append(f"{name}: {len(values)} '{label}' entries, expected {len(ARCH)}")
                continue
            for model, v in zip(ARCH, values):
                want = expected_counts(model, *workload)[i]
                if v != want:
                    errors.append(f"{name}: {model} {label} = {v:,}, expected {want:,}")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", action="append", default=[], help="also check the simulator logs in this folder")
    args = ap.parse_args()
    errors = []

    for model in ARCH:
        pe = load(model)
        shapes = expected_shapes(model)
        weights = [n for n in pe.layer_name_list if not is_kv(n)]
        got = Counter(tuple(pe.weight_dim[n]) for n in weights)
        n_ops, macs = expected_counts(model)
        if got != shapes:
            errors.append(f"{model}: {sum(got.values())} weight matrices, expected {sum(shapes.values())}; "
                          f"missing {dict(shapes - got)}, unexpected {dict(got - shapes)}")
        if len(pe.layer_name_list) != n_ops or logged_macs(pe) != macs:
            errors.append(f"{model}: {len(pe.layer_name_list)} ops and {logged_macs(pe):,} MACs, "
                          f"expected {n_ops} and {macs:,}")
        print(f"{model:34s} {len(weights):4d} weight matrices  {len(pe.layer_name_list):4d} ops  "
              f"{logged_macs(pe):>15,} MACs")

    for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        ops = total_ops_list(path)
        for model in ("gpt2-large", "gpt2-xl"):
            want = 2 * expected_counts(model)[1]
            if ops.get(model) != want:
                errors.append(f"{os.path.basename(path)}: total_ops_list[{model!r}] = {ops.get(model)}, "
                              f"expected {want}")

    for d in args.logs:
        errors += check_logs(d)

    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    print("[check_workloads]", f"FAIL ({len(errors)} problems)" if errors else "PASS")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
