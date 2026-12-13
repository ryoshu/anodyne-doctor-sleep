"""Unit tests for damped float64 SM downdating, R_C spectral gauge, LRU eviction, and tier routing."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from src.covariance import EigenspaceDiagnostics, Float64CovarianceState, SpectralGauge
from src.editors import batched_lru_evict
from src.memory import FrozenLoRATier, KeyBankTierRouter, LayerBandManager, LRUQueue, Rank1TraceStore


def _make_dummy_model(n_layers: int = 4, d_out: int = 16, d_in: int = 32) -> nn.Module:
    """Minimal Llama-like module hierarchy (`model.model.layers[l].mlp.down_proj`)."""

    class DummyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Linear(d_in, d_out, bias=False)

    class DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = DummyMLP()

    class DummyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([DummyLayer() for _ in range(n_layers)])

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = DummyInner()

        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            outs = []
            for layer in self.model.layers:
                outs.append(layer.mlp.down_proj(x))
            return outs

    return DummyModel()


def _make_psd_cov(d: int = 32, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(d, d, generator=g)
    return (a.T @ a) / d


def test_float64_sm_update_and_exact_downdate_roundtrip() -> None:
    cov = _make_psd_cov(32, seed=1)
    st = Float64CovarianceState(cov, ridge_lambda=0.1, beta=1.0, track_keys=True)
    p0 = st.p_inv.clone()

    g = torch.Generator().manual_seed(2)
    keys = [torch.randn(32, generator=g) for _ in range(5)]
    for i, k in enumerate(keys):
        st.update(k, weight=0.05, key_id=i)

    res = st.downdate_by_ids([0, 1, 2, 3, 4], damping_alpha=1.0)
    assert len(res.downdated_ids) == 5
    assert len(res.skipped_guard_ids) == 0
    assert torch.allclose(st.p_inv, p0, atol=1e-10, rtol=1e-10)
    assert len(st.active_keys) == 0


def test_float64_sm_damped_downdate_two_halves() -> None:
    cov = _make_psd_cov(24, seed=3)
    st = Float64CovarianceState(cov, ridge_lambda=0.1, beta=1.0, track_keys=True)
    p0 = st.p_inv.clone()

    k = torch.randn(24, generator=torch.Generator().manual_seed(4))
    st.update(k, weight=0.1, key_id=10)

    # First remove 50% of w, then remove 100% of remaining 50%
    res1 = st.downdate_by_ids([10], damping_alpha=0.5)
    assert res1.downdated_ids == [10]
    assert len(st.active_keys) == 1
    assert abs(st.active_keys[0].weight - 0.05) < 1e-12

    res2 = st.downdate_by_ids([10], damping_alpha=1.0)
    assert res2.downdated_ids == [10]
    assert len(st.active_keys) == 0
    assert torch.allclose(st.p_inv, p0, atol=1e-10, rtol=1e-10)


def test_spectral_gauge_matches_full_eigenspace_diagnostics() -> None:
    cov = _make_psd_cov(32, seed=5)
    gauge = SpectralGauge(cov)
    diag = EigenspaceDiagnostics(cov)

    g = torch.Generator().manual_seed(6)
    b = torch.randn(16, 1, generator=g)
    a = torch.randn(1, 32, generator=g)
    dw = b @ a

    fast_rc = gauge.rank1_r_c(a)
    full_rc = diag.energy_profile(dw)["c_weighted_ratio"]
    assert abs(fast_rc - full_rc) < 1e-4


def test_lru_queue_and_batched_eviction_active_vs_passive() -> None:
    model = _make_dummy_model(n_layers=2, d_out=16, d_in=32)
    w0 = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in (0, 1)}

    covs = {l: _make_psd_cov(32, seed=10 + l) for l in (0, 1)}
    cov_states = {l: Float64CovarianceState(covs[l], track_keys=True) for l in (0, 1)}
    store = Rank1TraceStore()
    lru = LRUQueue(capacity=3)

    g = torch.Generator().manual_seed(7)
    for eid in range(5):
        factors = {}
        for l in (0, 1):
            b = torch.randn(16, 1, generator=g) * 0.05
            a = torch.randn(1, 32, generator=g) * 0.05
            model.model.layers[l].mlp.down_proj.weight.data.add_(b @ a)
            factors[l] = (b.to(torch.float16), a.to(torch.float16))
            cov_states[l].update(torch.randn(32, generator=g), weight=0.05, key_id=eid)
        store.put(eid, factors)
        lru.push(eid)

    evict_ids = lru.pop_excess()
    assert evict_ids == [0, 1]
    assert lru.active_ids() == [2, 3, 4]

    stats = batched_lru_evict(
        model=model,
        cov_states=cov_states,
        evict_ids=evict_ids,
        layers=[0, 1],
        trace_store=store,
        active_trace=True,
        trace_eta=1.0,
    )
    assert stats.n_traces_unwritten == 2
    assert len(store) == 3

    # Evict remaining 3 ids and confirm weights return close to w0 (up to fp16 rounding)
    batched_lru_evict(
        model=model,
        cov_states=cov_states,
        evict_ids=[2, 3, 4],
        layers=[0, 1],
        trace_store=store,
        active_trace=True,
        trace_eta=1.0,
    )
    assert len(store) == 0
    for l in (0, 1):
        assert torch.allclose(model.model.layers[l].mlp.down_proj.weight.data, w0[l], atol=1e-3)


def test_keybank_tier_router_routing_and_abstention() -> None:
    d_in, d_out = 32, 16
    model = _make_dummy_model(n_layers=2, d_out=d_out, d_in=d_in)
    g = torch.Generator().manual_seed(99)

    # Create two orthogonal entry keys for Tier 0 and Tier 1
    k0 = torch.zeros(d_in)
    k0[0] = 1.0
    k1 = torch.zeros(d_in)
    k1[1] = 1.0
    k_unrelated = torch.zeros(d_in)
    k_unrelated[2] = 1.0

    dw0 = {l: torch.randn(d_out, d_in, generator=g) * 0.2 for l in (0, 1)}
    dw1 = {l: torch.randn(d_out, d_in, generator=g) * 0.2 for l in (0, 1)}

    tier0 = FrozenLoRATier.from_weight_deltas(tier_id=0, deltas=dw0, entry_keys=[k0], rank=16)
    tier1 = FrozenLoRATier.from_weight_deltas(tier_id=1, deltas=dw1, entry_keys=[k1], rank=16)

    router = KeyBankTierRouter(layers=[0, 1], abstention_threshold=0.80)
    router.add_tier(tier0)
    router.add_tier(tier1)

    # Batch of 3: [matches tier 0, matches tier 1, unrelated -> abstain]
    x = torch.stack([k0, k1, k_unrelated], dim=0).unsqueeze(1)  # (3, 1, d_in)

    with torch.no_grad():
        base_outs = model(x)
        router.attach(model)
        routed_outs = model(x)
        router.detach()

    assert router.n_calls == 3
    assert router.n_abstained == 1
    assert router.n_routed_by_tier[0] == 1
    assert router.n_routed_by_tier[1] == 1

    # Item 0 received dw0, Item 1 received dw1, Item 2 abstained (exact base output)
    for l in (0, 1):
        expected_0 = base_outs[l][0] + x[0] @ dw0[l].T
        expected_1 = base_outs[l][1] + x[1] @ dw1[l].T
        assert torch.allclose(routed_outs[l][0], expected_0, atol=2e-3)
        assert torch.allclose(routed_outs[l][1], expected_1, atol=2e-3)
        assert torch.allclose(routed_outs[l][2], base_outs[l][2], atol=1e-6)


def test_router_pins_prompt_route_when_continuation_matches_an_expert() -> None:
    model = _make_dummy_model(n_layers=1, d_in=2, d_out=2)
    expert_key, unrelated_key = torch.eye(2)
    tier = FrozenLoRATier.from_weight_deltas(7, {0: torch.eye(2)}, [expert_key], rank=2)
    router = KeyBankTierRouter([0], abstention_threshold=0.8)
    router.add_tier(tier)
    prompt = unrelated_key.reshape(1, 1, 2)
    continuation = torch.stack([unrelated_key, expert_key]).unsqueeze(0)
    base_prompt = model(prompt)[0]
    base = model(continuation)[0]

    router.attach(model)
    try:
        model(prompt)
        with router.reuse_last_route() as decision:
            assert decision == (None,)
            assert torch.equal(model(continuation)[0], base)
        assert router.n_calls == 1
        assert torch.allclose(model(continuation)[0], base + continuation)
        with router.reuse_last_route() as decision:
            assert decision == (7,)
            assert torch.allclose(model(prompt)[0], base_prompt + prompt)
        assert router.n_calls == 2
    finally:
        router.detach()


def test_functional_audit_counts_paired_regressions_and_gains() -> None:
    from scripts.run_functional_impact import paired_arc

    base = {"items": [{"correct": value} for value in [True, True, False, False, False]]}
    edited = {"items": [{"correct": value} for value in [True, False, True, True, False]]}
    summary = paired_arc(base, edited)

    assert summary["correct_both"] == 1
    assert summary["wrong_both"] == 1
    assert summary["left_only_correct"] == 1
    assert summary["right_only_correct"] == 2
    assert summary["right_minus_left_pp"] == 20.0


def test_layer_band_manager() -> None:
    mgr = LayerBandManager([[6, 7, 8], [9, 10, 11]])
    assert mgr.active_layers == [6, 7, 8]
    assert mgr.can_escalate
    new_band = mgr.escalate(step=1000, reason="kl>0.25")
    assert new_band == [9, 10, 11]
    assert mgr.frozen_bands == [[6, 7, 8]]
    assert not mgr.can_escalate
    with pytest.raises(RuntimeError):
        mgr.escalate(step=2000)


def test_tail_projector_idempotent_and_orthogonal() -> None:
    from scripts.run_homeostasis_sleep import TailProjector

    cov = _make_psd_cov(32, seed=42)
    diag = EigenspaceDiagnostics(cov)
    proj = TailProjector(cov, tail_frac=0.50)

    m = torch.randn(16, 32, generator=torch.Generator().manual_seed(43))
    m_tail = proj.project(m)
    # Idempotence: Pi(Pi(M)) == Pi(M)
    assert torch.allclose(proj.project(m_tail), m_tail, atol=1e-5)
    # Orthogonal to top-50% eigenspace of C_0
    assert float((m_tail @ diag.u_top50).abs().max().item()) < 1e-5


def test_uniform_shrinkage_matches_tail_shrinkage_frob_norm() -> None:
    from scripts.run_homeostasis_sleep import TailProjector, apply_homeostasis_step

    cov = _make_psd_cov(32, seed=50)
    proj = TailProjector(cov, tail_frac=0.50)

    m_tail = _make_dummy_model(n_layers=1, d_out=16, d_in=32)
    m_unif = _make_dummy_model(n_layers=1, d_out=16, d_in=32)
    m_unif.load_state_dict(m_tail.state_dict())

    base_snap = {0: m_tail.model.layers[0].mlp.down_proj.weight.detach().clone()}
    dw = torch.randn(16, 32, generator=torch.Generator().manual_seed(51)) * 0.2
    m_tail.model.layers[0].mlp.down_proj.weight.data.add_(dw)
    m_unif.model.layers[0].mlp.down_proj.weight.data.add_(dw)

    st_tail = apply_homeostasis_step(m_tail, "tail_shrinkage_sleep", [0], base_snap, {0: proj}, 0.015, 0.20, 1)
    st_unif = apply_homeostasis_step(m_unif, "uniform_shrinkage_sleep", [0], base_snap, {0: proj}, 0.015, 0.20, 1)
    assert abs(st_tail["mean_rel_pert_norm"] - st_unif["mean_rel_pert_norm"]) < 1e-5


