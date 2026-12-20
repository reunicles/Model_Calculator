"""Command line: ``rackplan models``, ``rackplan show``, ``rackplan plan``, ``rackplan compare``."""

from __future__ import annotations

import argparse
import sys

from . import hardware, hf, precision
from .planner import Efficiency, Planner, Workload

GB = 1e9


def _fmt_params(n: float) -> str:
    return f"{n / 1e12:.2f}T" if n >= 1e12 else f"{n / 1e9:.1f}B"


def _tokens(text: str) -> int:
    t = text.lower().replace(",", "")
    mult = 1
    if t.endswith("k"):
        mult, t = 1024, t[:-1]
    elif t.endswith("m"):
        mult, t = 1024 * 1024, t[:-1]
    return int(float(t) * mult)


def _precision(args: argparse.Namespace) -> precision.PrecisionPlan:
    native = hf.native_precision(args.model)
    pick = lambda key: precision.get(getattr(args, key) or native[key])  # noqa: E731
    return precision.PrecisionPlan(
        experts=pick("experts"),
        weights=pick("weights"),
        embeddings=pick("embeddings"),
        kv_cache=pick("kv_cache"),
    )


def _efficiency(args: argparse.Namespace) -> Efficiency:
    return Efficiency(compute=args.compute_eff, memory=args.memory_eff, network=args.network_eff,
                      layer_latency_us=args.layer_latency_us, max_batch_per_gpu=args.max_batch_per_gpu)


def cmd_models(_: argparse.Namespace) -> None:
    print(f"{'name':18} {'repo':32} {'total':>8} {'active':>8}  attention")
    for short, repo in hf.CATALOG.items():
        m = hf.load_model(repo)
        mix = ", ".join(f"{v} {k}" for k, v in m.attention_mix().items())
        print(f"{short:18} {repo:32} {_fmt_params(m.total_params):>8} {_fmt_params(m.active_params):>8}  {mix}")
    print("\nracks:", ", ".join(hardware.all_racks()))


def cmd_show(args: argparse.Namespace) -> None:
    m = hf.load_model(args.model)
    p = _precision(args)
    print(f"{m.repo}")
    print(f"  parameters      {_fmt_params(m.total_params)} total, {_fmt_params(m.active_params)} active per token")
    print(f"  layers          {len(m.layers)}: " + ", ".join(f"{v} {k}" for k, v in m.attention_mix().items()))
    print(f"  precision       {p.describe()}")
    print(f"  weights         {m.weight_bytes(p) / GB:,.0f} GB")
    print(f"  KV cache        {m.kv_bytes_per_token(p) / 1024:.2f} KiB per token"
          f" + {m.fixed_cache_bytes_per_seq(p) / 1e6:,.1f} MB fixed per sequence")
    for ctx in (8192, 131072, 1048576):
        print(f"                  {ctx // 1024:>5}K context: {m.cache_bytes_per_seq(ctx, p) / GB:,.2f} GB per sequence")
    for note in m.notes:
        print(f"  note            {note}")


def _plan_rows(args: argparse.Namespace, rack_keys: list[str]) -> None:
    m = hf.load_model(args.model)
    p = _precision(args)
    w = Workload(_tokens(args.input), _tokens(args.output))
    eff = _efficiency(args)
    print(f"{m.name}  |  {p.describe()}  |  {w.input_tokens:,} in / {w.output_tokens:,} out"
          f"  |  floor {args.min_tps:g} tok/s per user")
    print(f"weights {m.weight_bytes(p) / GB:,.0f} GB, cache {m.cache_bytes_per_seq(w.max_context, p) / GB:.2f} GB per sequence\n")
    header = (f"{'rack':24} {'GPUs/replica':>12} {'replicas':>8} {'batch':>6} {'tok/s/user':>10} "
              f"{'tok/s/rack':>11} {'+prefill':>10} {'HBM':>5} {'bound':>8} {'TTFT ms':>8}")
    print(header)
    print("-" * len(header))
    for key in rack_keys:
        rack = hardware.get(key)
        pl = Planner(m, rack, p, w, eff, compute_class=args.compute)
        if pl.min_gpus() is None:
            print(f"{rack.name:24} does not fit in one rack")
            continue
        pt = pl.best(args.min_tps, gpus=args.gpus)
        if pt is None:
            print(f"{rack.name:24} cannot reach {args.min_tps:g} tok/s per user")
            continue
        print(f"{rack.name:24} {pt.gpus:>12} {pt.replicas:>8} {pt.batch:>6} {pt.tokens_per_user:>10.0f} "
              f"{pt.tokens_per_rack:>11,.0f} {pl.output_tokens_per_rack_with_prefill(pt):>10,.0f} "
              f"{pt.hbm_used_frac:>5.0%} {pt.bound:>8} {pl.prefill_seconds(pt.gpus) * 1e3:>8.0f}")
        if args.verbose:
            print(f"{'':24} step {pt.step_s * 1e3:.1f} ms = max(compute {pt.compute_s * 1e3:.1f}, memory "
                  f"{pt.memory_s * 1e3:.1f}) + network {pt.network_s * 1e3:.1f} + latency {pt.overhead_s * 1e3:.1f}; "
                  f"min {pl.min_gpus()} GPUs to fit; prefill {pl.prefill_tokens_per_gpu():,.0f} tok/s/GPU")
            if rack.unconfirmed:
                print(f"{'':24} unconfirmed specs: {', '.join(rack.unconfirmed)}")
    print("\ntok/s/rack is decode only; +prefill also spends rack time on every request's prefill.\n"
          "Speed-of-light estimates: real serving stacks land below these. No speculative decoding;\n"
          "TTFT is one request on an idle replica.")


def cmd_plan(args: argparse.Namespace) -> None:
    _plan_rows(args, [args.rack])


def cmd_compare(args: argparse.Namespace) -> None:
    _plan_rows(args, list(hardware.all_racks()))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rackplan", description="Rack-scale inference planner for frontier MoE models")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list bundled models and racks").set_defaults(func=cmd_models)

    def model_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("model", help="short name (see `rackplan models`) or Hugging Face repo id")
        for key in ("experts", "weights", "embeddings", "kv_cache"):
            sp.add_argument(f"--{key.replace('_', '-')}", dest=key,
                            help=f"format for {key.replace('_', ' ')} (default: the checkpoint's own)")

    show = sub.add_parser("show", help="parameters, weight size and KV cache for a model")
    model_args(show)
    show.set_defaults(func=cmd_show)

    for name, func, help_ in (("plan", cmd_plan, "plan one rack"), ("compare", cmd_compare, "compare all racks")):
        sp = sub.add_parser(name, help=help_)
        model_args(sp)
        if name == "plan":
            sp.add_argument("--rack", default="vr200_nvl72")
        sp.add_argument("--input", default="8k", help="input tokens per request (e.g. 8k, 128k, 1m)")
        sp.add_argument("--output", default="1k", help="output tokens per request")
        sp.add_argument("--min-tps", type=float, default=50.0, help="minimum decode tokens/s per user")
        sp.add_argument("--gpus", type=int, help="fix GPUs per replica instead of searching")
        sp.add_argument("--compute", choices=["fp4", "fp8", "bf16"], help="tensor-core rate to use (default: from expert format)")
        sp.add_argument("--compute-eff", type=float, default=0.6)
        sp.add_argument("--memory-eff", type=float, default=0.8)
        sp.add_argument("--network-eff", type=float, default=0.7)
        sp.add_argument("--layer-latency-us", type=float, default=8.0)
        sp.add_argument("--max-batch-per-gpu", type=int, default=1024)
        sp.add_argument("-v", "--verbose", action="store_true")
        sp.set_defaults(func=func)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
