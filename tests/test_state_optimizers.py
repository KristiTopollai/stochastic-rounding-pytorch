import copy

import pytest
import torch

from sr_states import AdamWReferenceRN, AdamWReferenceSR, SGDMReferenceRN, SGDMReferenceSR
from sr_states.compiled import AdamWCompiledSR, SGDMCompiledSR
from sr_states.optim._state import StateOptimizer
from sr_states.triton import AdamWTriton, SGDMTriton, is_triton_available

OPTIMIZERS = [SGDMReferenceSR, AdamWReferenceSR, SGDMTriton, AdamWTriton]


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("parameter_dtype", [torch.float32, torch.bfloat16])
def test_checkpoint_keeps_state_precision(optimizer_class, state_dtype, parameter_dtype):
    p = torch.nn.Parameter(torch.ones(4, dtype=parameter_dtype))
    optimizer = optimizer_class([p], lr=0.01, state_dtype=state_dtype, seed=42)
    original = torch.tensor([0.0, -0.0, 1.003125, 0.503125], dtype=state_dtype)
    for name in optimizer._state_names:
        optimizer.state[p][name] = original.clone()
    if "exp_avg" in optimizer._state_names:
        optimizer.state[p]["step"] = 7
    optimizer.param_groups[0]["sr_step"] = 2**32 + 31
    checkpoint = copy.deepcopy(optimizer.state_dict())

    q = torch.nn.Parameter(p.detach().clone())
    restored = optimizer_class([q], lr=0.3, state_dtype=torch.float32, seed=99)
    seen = []
    restored.register_load_state_dict_post_hook(
        lambda opt: seen.append(opt.state[q][opt._state_names[0]].dtype)
    )
    restored.load_state_dict(checkpoint)
    assert seen == [state_dtype]
    for name in optimizer._state_names:
        actual = restored.state[q][name]
        assert actual.dtype == state_dtype
        bits = torch.int32 if state_dtype == torch.float32 else torch.int16
        assert torch.equal(actual.view(bits), original.view(bits))
        assert actual.data_ptr() != checkpoint["state"][0][name].data_ptr()
    assert restored.param_groups[0]["sr_step"] == 2**32 + 31
    assert restored.param_groups[0]["sr_seed"] == 42
    if "exp_avg" in optimizer._state_names:
        assert restored.state[q]["step"] == 7


@pytest.fixture
def cpu_state_kernels(monkeypatch):
    # Exercise shared bookkeeping on CPU; the real grouped kernels have separate GPU tests.
    for cls in (SGDMTriton, AdamWTriton):
        monkeypatch.setattr(cls, "_step_group", StateOptimizer._step_group)


@pytest.mark.parametrize("optimizer_class", OPTIMIZERS)
def test_steps_groups_missing_gradients_and_resume(optimizer_class, cpu_state_kernels):
    parameters = [torch.nn.Parameter(torch.linspace(-1, 1, 17)) for _ in range(3)]
    optimizer = optimizer_class(
        [{"params": parameters[:2]}, {"params": parameters[2:]}], lr=0.1, seed=4
    )
    state_count = len(optimizer._state_names)
    initial_bytes = 17 * 2 * state_count
    for index in (0, 2):
        parameters[index].grad = torch.ones_like(parameters[index]) * 0.103
    optimizer.step()
    assert parameters[1] not in optimizer.state
    assert optimizer.param_groups[0]["sr_step"] == 1
    assert optimizer.param_groups[1]["sr_step"] == 1
    state = optimizer.state[parameters[0]]
    assert sum(state[name].nbytes for name in optimizer._state_names) == initial_bytes

    resumed_parameters = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    resumed = optimizer_class(
        [{"params": resumed_parameters[:2]}, {"params": resumed_parameters[2:]}], lr=0.5
    )
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for i in range(4):
        for p, q in zip(parameters, resumed_parameters):
            p.grad = torch.sin(p.detach() + i)
            q.grad = p.grad.clone()
        optimizer.step()
        resumed.step()
        for p, q in zip(parameters, resumed_parameters):
            assert torch.equal(p, q)
            for name in optimizer._state_names:
                assert torch.equal(optimizer.state[p][name], resumed.state[q][name])
    if state_count == 2:
        assert [optimizer.state[p]["step"] for p in parameters] == [5, 4, 5]
    assert optimizer._rng_step() == 5


@pytest.mark.parametrize("optimizer_class", [AdamWTriton, SGDMTriton])
def test_closure_and_sparse_gradient(optimizer_class, cpu_state_kernels):
    p = torch.nn.Parameter(torch.ones(4))
    optimizer = optimizer_class([p], lr=0.01)

    def closure():
        optimizer.zero_grad()
        loss = p.square().sum()
        loss.backward()
        return loss

    assert optimizer.step(closure).item() == 4
    p.grad = torch.sparse_coo_tensor([[0]], [1.0], size=(4,), check_invariants=True)
    rng_step = optimizer._rng_step()
    with pytest.raises(RuntimeError, match="sparse"):
        optimizer.step()
    assert optimizer._rng_step() == rng_step + 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": -1},
        {"lr": float("nan")},
        {"eps": -1},
        {"eps": float("inf")},
        {"betas": (0.9, 1)},
        {"betas": (float("nan"), 0.9)},
        {"weight_decay": -1},
        {"state_dtype": torch.int32},
        {"rounding": "invalid"},
        {"block_size": 64},
    ],
)
def test_adamw_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        AdamWTriton([torch.nn.Parameter(torch.ones(1))], **kwargs)


def invalid_group_options(optimizer, group):
    formats = group["state_format"]
    name = optimizer._state_names[0]
    edits = [
        ("lr", float("nan")),
        ("lr", -1.0),
        ("state_format", {k: v for k, v in formats.items() if k != name}),
        ("state_format", {**formats, "unknown": formats[name]}),
    ]
    for field, value in [("dtype", torch.int32), ("rounding", "unregistered")]:
        edits.append(("state_format", {**formats, name: {**formats[name], field: value}}))
    if optimizer._forced_rounding == "nearest":
        edits.append(
            ("state_format", {**formats, name: {**formats[name], "rounding": "stochastic"}})
        )
    if "betas" in group:
        edits.extend([("eps", float("inf")), ("betas", (0.9, 1.0))])
    else:
        edits.append(("momentum", 1.0))
    if "block_size" in group:
        edits.append(("block_size", 100))
    return edits


TRITON_GPU = pytest.mark.skipif(not is_triton_available(), reason="requires CUDA and Triton")


@pytest.mark.parametrize(
    "cls,device",
    [
        (cls, "cpu")
        for cls in (*OPTIMIZERS, AdamWReferenceRN, SGDMReferenceRN, AdamWCompiledSR, SGDMCompiledSR)
    ]
    + [pytest.param(cls, "cuda", marks=TRITON_GPU) for cls in (AdamWTriton, SGDMTriton)],
)
def test_step_rejects_invalid_second_group(cls, device, monkeypatch, request):
    if device == "cpu" and cls in (AdamWTriton, SGDMTriton):
        request.getfixturevalue("cpu_state_kernels")
    options = (
        {"compile_kwargs": {"backend": "eager"}} if cls in (AdamWCompiledSR, SGDMCompiledSR) else {}
    )
    p, q = (torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(2))
    optimizer = cls([{"params": [p]}, {"params": [q]}], lr=0.1, **options)
    p.grad, q.grad = torch.ones_like(p), torch.ones_like(q)
    optimizer.step()

    def state_bytes():
        return [
            tensor.detach().view(torch.uint8).clone()
            for param in (p, q)
            for tensor in (
                param,
                *(optimizer.state[param][name] for name in optimizer._state_names),
            )
        ]

    before = state_bytes()
    second = optimizer.param_groups[1]
    for key, value in invalid_group_options(optimizer, second):
        with monkeypatch.context() as patch:
            patch.setitem(second, key, value)
            with pytest.raises(ValueError):
                optimizer.step()
        assert all(torch.equal(a, b) for a, b in zip(before, state_bytes()))
        assert [g["sr_step"] for g in optimizer.param_groups] == [1, 1]
        if optimizer._uses_step:
            assert [optimizer.state[param]["step"] for param in (p, q)] == [1, 1]

    optimizer.step()
    assert [g["sr_step"] for g in optimizer.param_groups] == [2, 2]
    if optimizer._uses_step:
        assert [optimizer.state[param]["step"] for param in (p, q)] == [2, 2]
