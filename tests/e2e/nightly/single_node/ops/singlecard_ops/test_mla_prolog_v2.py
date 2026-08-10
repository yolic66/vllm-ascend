import gc

import pytest
import torch
import torch_npu

HE = 7168
HCQ = 1536
HCKV = 512
D = 128
DR = 64
HEAD_NUM = 2
BLOCK_NUM = 4
TOKEN_NUM = 4


def _skip_if_mla_prolog_v2_unavailable() -> None:
    if not hasattr(torch_npu, "npu_mla_prolog_v2"):
        pytest.skip("requires torch_npu.npu_mla_prolog_v2")
    if "910" not in torch.npu.get_device_name():
        pytest.skip("npu_mla_prolog_v2 is supported on Ascend A2/A3")


def _format_nz(tensor: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(tensor.contiguous(), 29)


def _make_dim0_strided_cache(
    shape: tuple[int, ...],
    stride_factor: int,
    dtype: torch.dtype,
    padding_value: float | int,
) -> tuple[torch.Tensor, torch.Tensor]:
    backing = torch.full((shape[0] * stride_factor, *shape[1:]), padding_value, dtype=dtype, device="npu")
    cache = backing[::stride_factor]
    cache.zero_()
    return cache, backing


def _build_inputs(quant_case: str, block_size: int) -> tuple[list[torch.Tensor], dict, torch.dtype]:
    token_x = torch.randn((TOKEN_NUM, HE), dtype=torch.bfloat16, device="npu")
    weight_dq = _format_nz(torch.randn((HE, HCQ), dtype=torch.bfloat16, device="npu"))
    weight_uq_qr_dtype = torch.int8 if quant_case.startswith("partial") else torch.bfloat16
    if weight_uq_qr_dtype == torch.int8:
        weight_uq_qr = torch.randint(-4, 5, (HCQ, HEAD_NUM * (D + DR)), dtype=torch.int8, device="npu")
    else:
        weight_uq_qr = torch.randn((HCQ, HEAD_NUM * (D + DR)), dtype=torch.bfloat16, device="npu")
    weight_uq_qr = _format_nz(weight_uq_qr)
    weight_uk = torch.randn((HEAD_NUM, D, HCKV), dtype=torch.bfloat16, device="npu")
    weight_dkv_kr = _format_nz(torch.randn((HE, HCKV + DR), dtype=torch.bfloat16, device="npu"))
    gamma_cq = torch.randn((HCQ,), dtype=torch.bfloat16, device="npu")
    gamma_ckv = torch.randn((HCKV,), dtype=torch.bfloat16, device="npu")
    rope_sin = torch.randn((TOKEN_NUM, DR), dtype=torch.bfloat16, device="npu")
    rope_cos = torch.randn((TOKEN_NUM, DR), dtype=torch.bfloat16, device="npu")
    cache_index = torch.tensor(
        [0, block_size + block_size - 1, 2 * block_size + 1, 3 * block_size + block_size // 2],
        dtype=torch.int64,
        device="npu",
    )

    kwargs = {}
    cache_dtype = torch.bfloat16
    if quant_case.startswith("partial"):
        kwargs["dequant_scale_w_uq_qr"] = torch.rand((1, HEAD_NUM * (D + DR)), dtype=torch.float32, device="npu")
    if quant_case == "partial_int8_cache":
        cache_dtype = torch.int8
        kwargs["quant_scale_ckv"] = torch.rand((1, HCKV), dtype=torch.float32, device="npu")
        kwargs["quant_scale_ckr"] = torch.rand((1, DR), dtype=torch.float32, device="npu")

    args = [
        token_x,
        weight_dq,
        weight_uq_qr,
        weight_uk,
        weight_dkv_kr,
        gamma_cq,
        gamma_ckv,
        rope_sin,
        rope_cos,
        cache_index,
    ]
    return args, kwargs, cache_dtype


@pytest.mark.parametrize("cache_mode", ["PA_BSND", "PA_NZ"])
@pytest.mark.parametrize(
    "quant_case,block_size",
    [
        pytest.param("no_quant", 16, id="bf16-bs16"),
        pytest.param("no_quant", 128, id="bf16-bs128"),
        pytest.param("partial_bf16_cache", 16, id="partial-bf16-cache"),
        pytest.param("partial_int8_cache", 128, id="partial-int8-cache"),
    ],
)
@torch.inference_mode()
def test_mla_prolog_v2_noncontiguous_cache_dim0(quant_case: str, block_size: int, cache_mode: str):
    """A2/A3 MLAPO must preserve logical results for dim0-strided PA caches."""
    _skip_if_mla_prolog_v2_unavailable()
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(0)

    args, kwargs, cache_dtype = _build_inputs(quant_case, block_size)
    kv_shape = (BLOCK_NUM, block_size, 1, HCKV)
    kr_shape = (BLOCK_NUM, block_size, 1, DR)
    kv_contiguous = torch.zeros(kv_shape, dtype=cache_dtype, device="npu")
    kr_contiguous = torch.zeros(kr_shape, dtype=cache_dtype, device="npu")
    expected = torch_npu.npu_mla_prolog_v2(*args, kv_contiguous, kr_contiguous, cache_mode=cache_mode, **kwargs)

    kv_cache, kv_backing = _make_dim0_strided_cache(kv_shape, 2, cache_dtype, 7)
    kr_cache, kr_backing = _make_dim0_strided_cache(kr_shape, 3, cache_dtype, -5)
    actual = torch_npu.npu_mla_prolog_v2(*args, kv_cache, kr_cache, cache_mode=cache_mode, **kwargs)
    torch.npu.synchronize()

    assert not kv_cache.is_contiguous()
    assert not kr_cache.is_contiguous()
    assert kv_cache.stride(0) == 2 * block_size * HCKV
    assert kr_cache.stride(0) == 3 * block_size * DR
    assert actual[2].is_set_to(kv_cache)
    assert actual[3].is_set_to(kr_cache)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(kv_cache, kv_contiguous, rtol=0, atol=0)
    torch.testing.assert_close(kr_cache, kr_contiguous, rtol=0, atol=0)
    assert torch.equal(kv_backing[1::2], torch.full_like(kv_backing[1::2], 7))
    assert torch.equal(kr_backing[1::3], torch.full_like(kr_backing[1::3], -5))
    assert torch.equal(kr_backing[2::3], torch.full_like(kr_backing[2::3], -5))

    del expected, actual, args, kwargs
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
