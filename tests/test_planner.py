import pytest

from rackplan import hardware, hf, precision
from rackplan.planner import Efficiency, Planner, Workload


@pytest.fixture(scope="module")
def planner():
    model = hf.load_model("glm-5.3")
    fp8 = precision.get("fp8")
    plan = precision.PrecisionPlan(fp8, fp8, precision.get("bf16"), fp8)
    return Planner(model, hardware.get("vr200_nvl72"), plan, Workload(8192, 1024))


def test_minimum_gpus_hold_the_weights(planner):
    n = planner.min_gpus()
    assert n is not None
    assert planner.usable_hbm(n) > planner.weight_bytes()
    assert planner.usable_hbm(n - 1) <= planner.weight_bytes() + planner.cache_bytes_per_seq()


def test_bigger_batch_is_slower_per_user_but_faster_overall(planner):
    small, large = planner.decode(8, 8), planner.decode(8, 512)
    assert small.tokens_per_user > large.tokens_per_user
    assert large.tokens_per_replica > small.tokens_per_replica


def test_single_sequence_decode_is_memory_bound(planner):
    assert planner.decode(8, 1).bound in ("memory", "latency")


def test_best_respects_per_user_floor(planner):
    pt = planner.best(min_tokens_per_user=80)
    assert pt is not None and pt.tokens_per_user >= 80


def test_prefill_cost_lowers_rack_throughput(planner):
    pt = planner.best(min_tokens_per_user=50)
    assert planner.output_tokens_per_rack_with_prefill(pt) < pt.tokens_per_rack


def test_moe_touches_fewer_experts_at_small_batch():
    moe = hf.load_model("deepseek-v4-pro").moe_layers()[0]
    assert moe.experts_touched(1) == pytest.approx(moe.top_k)
    assert moe.experts_touched(10_000) == pytest.approx(moe.n_experts, rel=1e-3)


def test_efficiency_factors_scale_results():
    model = hf.load_model("glm-5.3")
    fp8 = precision.get("fp8")
    plan = precision.PrecisionPlan(fp8, fp8, fp8, fp8)
    rack = hardware.get("mi455x_helios")
    fast = Planner(model, rack, plan, Workload(), Efficiency(memory=0.9)).decode(4, 1)
    slow = Planner(model, rack, plan, Workload(), Efficiency(memory=0.45)).decode(4, 1)
    assert slow.step_s > fast.step_s
