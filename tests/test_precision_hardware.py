import pytest

from rackplan import hardware, precision


def test_block_scaled_formats_include_scale_overhead():
    assert precision.get("nvfp4").bits == 4.5
    assert precision.get("mxfp4").bits == 4.25
    assert precision.get("bfloat16").bytes == 2


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError):
        precision.get("int3")


def test_both_racks_load_with_72_gpus():
    racks = hardware.all_racks()
    assert set(racks) == {"vr200_nvl72", "mi455x_helios"}
    for rack in racks.values():
        assert rack.gpus_per_rack == 72
        assert rack.flops("fp4") > rack.flops("fp8") > rack.flops("bf16")


def test_vr200_uses_dense_fp4_not_the_sparse_headline():
    vr = hardware.get("vr200_nvl72")
    assert vr.flops("fp4") == pytest.approx(35e15)
    assert vr.hbm_bytes == pytest.approx(288e9)


def test_unconfirmed_specs_are_flagged():
    assert "fp4" in hardware.get("mi455x_helios").unconfirmed
