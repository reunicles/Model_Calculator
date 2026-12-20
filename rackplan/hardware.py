"""Rack hardware profiles, loaded from the TOML files in rackplan/hardware/."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HARDWARE_DIR = Path(__file__).parent / "hardware"


@dataclass(frozen=True)
class Rack:
    key: str
    name: str
    gpu_name: str
    gpus_per_rack: int
    hbm_bytes: float  # per GPU
    hbm_bw: float  # bytes/s per GPU
    scale_up_bw: float  # bytes/s per GPU, one direction
    scale_out_bw: float  # bytes/s per GPU, one direction
    dense_flops: dict[str, float]  # FLOP/s per GPU by compute class (fp4, fp8, bf16, fp32)
    unconfirmed: tuple[str, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)

    def flops(self, compute: str) -> float:
        return self.dense_flops[compute]


def load(path: Path) -> Rack:
    data = tomllib.loads(path.read_text())
    gpu = data["gpu"]
    confirmed = data.get("confirmed", {})
    return Rack(
        key=data["key"],
        name=data["name"],
        gpu_name=data["gpu_name"],
        gpus_per_rack=data["gpus_per_rack"],
        hbm_bytes=gpu["hbm_gb"] * 1e9,
        hbm_bw=gpu["hbm_tb_s"] * 1e12,
        scale_up_bw=gpu["scale_up_tb_s"] * 1e12,
        scale_out_bw=gpu["scale_out_tb_s"] * 1e12,
        dense_flops={k: v * 1e15 for k, v in gpu["dense_pflops"].items()},
        unconfirmed=tuple(k for k, ok in confirmed.items() if not ok),
        sources=data.get("sources", {}),
    )


def all_racks() -> dict[str, Rack]:
    racks = (load(p) for p in sorted(HARDWARE_DIR.glob("*.toml")))
    return {r.key: r for r in racks}


def get(key: str) -> Rack:
    racks = all_racks()
    if key not in racks:
        raise ValueError(f"unknown rack {key!r}; choose from {', '.join(racks)}")
    return racks[key]
