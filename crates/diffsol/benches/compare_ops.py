#!/usr/bin/env python3
"""Compare lin_alg_ops criterion benchmarks.

Two modes:

1. Two baselines, the same backends (for example a branch against main):

    # On main
    cargo bench --bench lin_alg_ops -- --save-baseline main
    # On the branch
    cargo bench --bench lin_alg_ops -- --save-baseline branch
    python3 crates/diffsol/benches/compare_ops.py --base main --branch branch

2. Two backends in one run (for example `cuda` against `cuda_oxide`, from
   `just cuda-compare-bench`):

    python3 crates/diffsol/benches/compare_ops.py --backends cuda,cuda_oxide

   The ratio is (first backend) / (second backend). The parity target is a ratio of at most
   --target (default 1.05). Use --baseline to read a saved baseline instead of the last run.

Output: performance_la_report.md (change it with --output).
"""

import argparse
import json
import math
import os
import re


def load_estimates(root, baseline_name):
    """Load criterion estimates for one baseline.

    Returns {(op, backend, size): mean_ns}. Each benchmark directory holds
    `<baseline>/benchmark.json` (the ids) and `<baseline>/estimates.json`. When a benchmark
    has no `<baseline>` directory, `new` (the last run) is used.
    """
    estimates = {}
    for dirpath, dirnames, filenames in os.walk(root):
        if "benchmark.json" not in filenames or "estimates.json" not in filenames:
            continue
        here = os.path.basename(dirpath)
        parent = os.path.dirname(dirpath)
        if here == baseline_name:
            pass
        elif here == "new" and not os.path.isdir(os.path.join(parent, baseline_name)):
            pass
        else:
            continue
        with open(os.path.join(dirpath, "benchmark.json")) as f:
            bench = json.load(f)
        key = parse_id(bench)
        if key is None:
            continue
        with open(os.path.join(dirpath, "estimates.json")) as f:
            data = json.load(f)
        estimates[key] = data["mean"]["point_estimate"]
    return estimates


def parse_id(bench):
    """(op, backend, size) from criterion's benchmark.json.

    lin_alg_ops names each group `<op>/<backend>`. A group that has more than one function
    (`stage_accumulate`, `ger_cols`) adds the function id to the op.
    """
    group = bench.get("group_id") or ""
    if "/" not in group:
        return None
    op, backend = group.rsplit("/", 1)
    function = bench.get("function_id")
    if function:
        op = f"{op}/{function}"
    size = bench.get("value_str") or ""
    return op, backend, size


def size_key(size):
    """Sort key for sizes such as `100`, `100_nbatch8` and `n100_nbatch8x4`."""
    return [int(n) for n in re.findall(r"\d+", size)] or [math.inf]


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fmt_ns(v):
    if v >= 1e6:
        return f"{v / 1e6:.2f}ms"
    if v >= 1e3:
        return f"{v / 1e3:.1f}µs"
    return f"{v:.1f}"


def flag(ratio, target):
    if ratio > target:
        return "🔴"
    if ratio < 1.0 / target:
        return "🟢"
    return "⚪"


# Ops in the order that matters most for the ODE solvers (lower first).
PRIORITY = {
    "axpy": 1, "copy_from": 2, "sub_assign": 3, "add_assign": 4,
    "squared_norm": 5, "axpy_v": 6, "copy_from_view": 7,
    "add_ref_ref": 8, "sub_ref_ref": 9, "gemv": 10, "gemv_batched": 10,
    "lu_factor": 10, "lu_solve": 10, "lu_solve_sens": 10, "newton_sens": 10,
    "matrix_column": 11, "gemv_cols": 12, "ger_cols": 12, "stage_accumulate": 12,
    "update_backward_diff": 12, "mul_cols_by": 12,
    "fill": 13, "fill_batched": 13, "mat_fill": 13,
    "scalar_mul_assign": 14, "scalar_mul": 15,
    "scalar_div": 16, "component_mul_assign": 17, "component_div_assign": 18,
    "norm": 19, "norm_l2": 19, "set_column": 20, "scale_add_and_assign": 21,
    "matrix_copy_from": 22, "add_column_to_vector": 23,
    "add_owned_lhs": 23, "sub_owned_lhs": 23,
    "from_diagonal": 24, "from_element": 25, "from_vec": 26,
    "zeros": 27, "clone": 28, "as_view": 29, "as_view_mut": 30,
    "len": 31, "clone_as_vec": 32, "as_slice": 33, "as_mut_slice": 34,
    "set_index": 35, "get_index": 36, "root_finding": 37,
    "for_each_batch": 38, "for_each_batch_host": 38, "for_each_elem": 38,
}


def priority(op):
    return PRIORITY.get(op.split("/", 1)[0], 99)


def build_results(args):
    """A list of dicts with op, backend, size, a, b and ratio = a / b."""
    results = []
    if args.backends:
        first, second = args.backends
        est = load_estimates(args.criterion_dir, args.baseline)
        for (op, backend, size), a in est.items():
            if backend != first:
                continue
            b = est.get((op, second, size))
            if b is None:
                continue
            results.append(
                {"op": op, "backend": f"{first}/{second}", "size": size,
                 "a": a, "b": b, "ratio": a / b}
            )
        labels = (first, second)
    else:
        base = load_estimates(args.criterion_dir, args.base)
        branch = load_estimates(args.criterion_dir, args.branch)
        for key in set(base) & set(branch):
            op, backend, size = key
            results.append(
                {"op": op, "backend": backend, "size": size,
                 "a": branch[key], "b": base[key], "ratio": branch[key] / base[key]}
            )
        labels = (args.branch, args.base)
    results.sort(key=lambda r: (priority(r["op"]), r["op"], r["backend"], size_key(r["size"])))
    return results, labels


def report(results, labels, args):
    a_label, b_label = labels
    t = args.target
    ops = sorted({r["op"] for r in results}, key=lambda o: (priority(o), o))
    lines = ["# Linear Algebra Performance Report", ""]
    if args.backends:
        lines.append(
            f"**Backends:** `{a_label}` against `{b_label}`, baseline `{args.baseline}`. "
            f"Ratio = {a_label} / {b_label}. Parity target: ratio ≤ {t}."
        )
    else:
        lines.append(f"**Branch:** `{a_label}`  |  **Baseline:** `{b_label}`. Ratio = branch / base.")
    lines.append("")
    lines.append(f"**{len(results)}** benchmark points across **{len(ops)}** operations.")
    lines.append("")

    lines.append("## Summary by operation")
    lines.append("")
    lines.append("| Operation | Backend | GeoMean ratio | Min | Max | Points over target |")
    lines.append("|---|---|---|---|---|---|")
    groups = {}
    for r in results:
        groups.setdefault((r["op"], r["backend"]), []).append(r["ratio"])
    for (op, backend) in sorted(groups, key=lambda k: (priority(k[0]), k)):
        rs = groups[(op, backend)]
        gm = geomean(rs)
        over = sum(1 for x in rs if x > t)
        lines.append(
            f"| {op} | {backend} | {gm:.3f} {flag(gm, t)} | {min(rs):.3f} | {max(rs):.3f} "
            f"| {over}/{len(rs)} |"
        )
    lines.append("")

    lines.append("## Top 15 slowest ratios")
    lines.append("")
    lines.append(f"| Op | Backend | Size | {a_label} | {b_label} | Ratio |")
    lines.append("|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda x: x["ratio"], reverse=True)[:15]:
        lines.append(
            f"| {r['op']} | {r['backend']} | {r['size']} | {fmt_ns(r['a'])} | {fmt_ns(r['b'])} "
            f"| {r['ratio']:.3f} {flag(r['ratio'], t)} |"
        )
    lines.append("")

    lines.append("## All points (ns)")
    lines.append("")
    for op in ops:
        lines.append(f"### {op}")
        lines.append("")
        lines.append(f"| Backend | Size | {a_label} | {b_label} | Ratio |")
        lines.append("|---|---|---|---|---|")
        for r in results:
            if r["op"] != op:
                continue
            lines.append(
                f"| {r['backend']} | {r['size']} | {fmt_ns(r['a'])} | {fmt_ns(r['b'])} "
                f"| {r['ratio']:.3f} {flag(r['ratio'], t)} |"
            )
        lines.append("")

    gm_all = geomean([r["ratio"] for r in results])
    n_over = sum(1 for r in results if r["ratio"] > t)
    n_under = sum(1 for r in results if r["ratio"] < 1.0 / t)
    summary = (
        f"Geometric mean ratio: {gm_all:.4f} ({n_over} points over {t}, "
        f"{n_under} points under {1.0 / t:.3f}, out of {len(results)})"
    )
    lines.append(f"**{summary}**")
    lines.append("")
    return "\n".join(lines), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--criterion-dir", default="target/criterion",
                        help="the criterion output directory")
    parser.add_argument("--branch", default="branch", help="baseline mode: the branch baseline")
    parser.add_argument("--base", default="main", help="baseline mode: the base baseline")
    parser.add_argument("--backends", default=None,
                        help="backend mode: two backend labels, `first,second`, "
                             "for example `cuda,cuda_oxide`")
    parser.add_argument("--baseline", default="new",
                        help="backend mode: the baseline to read (default: the last run)")
    parser.add_argument("--target", type=float, default=1.05,
                        help="ratio above which a point is flagged (default 1.05)")
    parser.add_argument("--output", default="performance_la_report.md")
    args = parser.parse_args()
    if args.backends:
        args.backends = [b.strip() for b in args.backends.split(",")]
        if len(args.backends) != 2:
            parser.error("--backends needs exactly two labels, for example cuda,cuda_oxide")

    results, labels = build_results(args)
    if not results:
        raise SystemExit(f"no matching benchmark points under {args.criterion_dir}")
    text, summary = report(results, labels, args)
    with open(args.output, "w") as f:
        f.write(text)
    print(f"Report: {args.output}  {summary}")


if __name__ == "__main__":
    main()
