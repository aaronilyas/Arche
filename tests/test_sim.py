"""Tests of the simulators: analytic rollouts, regime crossings, gradients, and conservation in diagrams.
Inputs: `stdlib/` files and `.arc` source `str`s; outputs: assertions on `StepResult`s and `DifferentiableStep`s."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

import arche
from arche import DifferentiableSystem, SystemSimulator, compile_system

STDLIB = Path(__file__).parents[1] / "stdlib"
DIFFUSION = arche.load(STDLIB / "physics/diffusion.arc", STDLIB / "core/traits.arc")
D, K = 6.7e-10, 2e4

# The spring's length, and with it the validity of Hooke's law, follows from the load `m`.
SPRING = """
field Hooke { x: m; v: m/s; m: kg; w: 1/s; L: m; limit: m; regime: x < limit; assume: x > -0.1 * L; }
system Spring : Hooke {
    params: m = 2 kg, w = 3 Hz, L = 1 m, limit = 0.5 * L, x = 0.2 m, v = 0 m/s;
    eq: ddt(x) = v;
    eq: m * ddt(v) + m * w^2 * x = 0;
}
"""


@pytest.mark.parametrize("method", ["rk4", "scipy"])
def test_diffusion_rollout_matches_modal_decay(method: str) -> None:
    system = compile_system(DIFFUSION)
    assert (system.name, system.dynamic, len(system.regimes)) == ("GlucoseInWater", ("c",), 6)
    simulator = SystemSimulator(system)
    results = simulator.rollout({"c": 5.0, "k": K}, 20, dt=0.5, method=method)
    for i, result in enumerate(results, start=1):
        assert result.next_state["c"] == pytest.approx(5.0 * math.exp(-D * K**2 * 0.5 * i), rel=1e-5)
        assert result.valid and result.consequences == () and min(result.regime_margins.values()) > 0
    assert results[0].derived["decay"] == pytest.approx(D * K**2)
    # A long, stiff step must not turn the concentration negative; without `k`, it follows from `L`.
    assert simulator.step({}, dt=100.0, method="scipy").valid

    # The same mode as a field on a grid, with caller-supplied operators.
    n, length = 128, 2 * math.pi / K
    dx = length / n
    operators = {
        "grad": lambda u, _: (np.roll(u, -1) - u) / dx,
        "div": lambda u, _: (u - np.roll(u, 1)) / dx,
        "laplacian": lambda u, _: (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2,
    }
    grid = SystemSimulator.from_source(DIFFUSION, spatial_mode="external", operators=operators)
    wave = np.cos(K * dx * np.arange(n))
    result = grid.step({"c": 5 + wave}, controls={"k": K}, dt=2e-3, method=method)
    decayed = 5 + wave * math.exp(-D * K**2 * 2e-3)
    np.testing.assert_allclose(result.next_state["c"], decayed, rtol=1e-6)
    assert result.valid


def test_breakdowns_become_consequences() -> None:
    def codes(result: arche.StepResult) -> set[str]:
        return {consequence.split(":")[0] for consequence in result.consequences}

    # Uphill diffusion as a control, as a (rejected) parameter, and as the wrong sign in Fick's first law.
    simulator = SystemSimulator.from_source(DIFFUSION)
    by_control = simulator.step({"c": 5.0}, controls={"D": -D})
    by_source = SystemSimulator.from_source(DIFFUSION.replace("D = 6.7", "D = -6.7")).step({"c": 5.0})
    assert by_control == by_source and by_control.next_state["c"] > 5.0
    assert by_control.regime_margins["D > 0"] == pytest.approx(-D)
    assert by_control.violations["D > 0"] == pytest.approx(D / 1e-12)
    wrong_sign = SystemSimulator.from_source(DIFFUSION.replace("J = -D *", "J = D *")).step({"c": 5.0})
    assert wrong_sign.regime_margins["sigma >= 0"] < 0 and not wrong_sign.valid
    assert wrong_sign.equation_residuals["ddt(c) = D * laplacian(c)"] > 0
    assert codes(wrong_sign) == {"equation_violated", "regime_violated"}

    # Runaway growth keeps the last finite state, whatever the method.
    for method, dt in (("euler", 1e300), ("rk4", 1e100), ("scipy", 1e3)):
        results = simulator.rollout({"c": 5.0}, 2, controls_seq={"D": -1.0}, dt=dt, method=method)
        assert [r.next_state["c"] for r in results] == [5.0, 5.0]
        assert all("non_finite" in codes(r) and not r.valid for r in results)
    assert codes(simulator.step({"c": 5.0}, dt=100.0)) == {"step_inaccurate"}
    # Whatever leaves the physics undetermined is an error in the call or the program.
    with pytest.raises(ValueError, match="no quantities DD"):
        simulator.step({"c": 5.0}, controls={"DD": 1.0})
    with pytest.raises(ValueError, match=r"needs `div\(J\)`|needs `grad\(c\)`"):
        SystemSimulator.from_source(DIFFUSION, spatial_mode="external").step({"c": 5.0})


def test_margins_change_sign_when_a_rollout_crosses_a_boundary() -> None:
    simulator = SystemSimulator.from_source(SPRING)
    results = simulator.rollout({}, 40, dt=0.05)
    for i, result in enumerate(results, start=1):
        x = 0.2 * math.cos(3 * 0.05 * i)
        assert result.next_state["x"] == pytest.approx(x, abs=1e-4)
        assert result.valid and result.regime_margins["x < limit"] == pytest.approx(0.5 - x, abs=1e-4)
        [margin] = result.assumption_margins.values()
        assert margin == pytest.approx(x + 0.1, abs=1e-4)
        # Leaving an idealization is reported, but does not make the state invalid.
        assert (margin < 0) == any(c.startswith("assumption_violated") for c in result.consequences)
    signs = [min(r.assumption_margins.values()) > 0 for r in results]
    assert signs[0] and not all(signs) and signs[-1]

    # `limit = 0.5 * L` follows a control of `L`, although it has a static value.
    shortened = simulator.step({}, controls={"L": 0.3}, dt=0.01)
    assert shortened.regime_margins["x < limit"] < 0 and not shortened.valid


def test_differentiable_system_matches_and_descends_to_valid_physics() -> None:
    simulator, module = SystemSimulator.from_source(DIFFUSION), DifferentiableSystem.from_source(DIFFUSION)
    for scale, method in ((1.0, "rk4"), (-1.0, "euler")):
        controls = {"D": scale * D, "k": K}
        expected = simulator.step({"c": 5.0}, controls=controls, dt=0.5, method=method)
        step = module({"c": torch.tensor([5.0], dtype=torch.float64)}, controls, 0.5, method)
        assert {n: v.item() for n, v in step.derived.items()} == pytest.approx(expected.derived, rel=1e-12)
        assert step.next_state["c"].item() == pytest.approx(expected.next_state["c"], rel=1e-12)
        assert (step.regime_penalty.item() > 0) == (not expected.valid)

    # Diffusivity in units of `D`, and a prediction of the concentration and the flux.
    def loss(c: torch.Tensor, d: torch.Tensor, predicted: torch.Tensor, flux: torch.Tensor) -> torch.Tensor:
        return module.physics_loss({"c": c}, {"c": predicted, "J": flux * 1e-5}, {"D": d * D, "k": K}, dt=0.5)

    point = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in (5.0, -0.5, -1.0, 2.0)]
    assert torch.autograd.gradcheck(loss, point)
    gradients = torch.autograd.grad(loss(*point), point)
    assert all(torch.isfinite(g) and g != 0 for g in gradients)

    # Descent drives an uphill diffusivity and a negative predicted concentration back into the regime.
    d, predicted = point[1], point[2]
    optimizer = torch.optim.Adam([d, predicted], lr=0.05)
    for _ in range(400):
        optimizer.zero_grad()
        total = module.physics_loss({"c": 5.0}, {"c": predicted}, {"D": d * D, "k": K}, dt=0.5)
        total.backward()
        optimizer.step()
    exact = 5.0 * math.exp(-d.item() * D * K**2 * 0.5)
    assert d.item() > 0 and predicted.item() == pytest.approx(exact, rel=1e-2) and total.item() < 1e-3


def test_conservation_residuals_quantify_imbalance() -> None:
    source = """
    trait Conserves { I: A; }
    diagram Circuit {
        node supply (out: A);
        node junction : Conserves (in i: A, out a: A, out b: A);
        node load (in a: A, in b: A);
        wire supply.out -> junction.i;
        wire junction.a -> load.a;
        wire junction.b -> load.b;
    }
    """
    simulator, module = SystemSimulator.from_source(source), DifferentiableSystem.from_source(source)
    balance = "junction.i == junction.a + junction.b"
    # Flows may be given at either end of a wire.
    balanced = {"supply.out": 5.0, "load.a": 2.0, "junction.b": 3.0}
    result = simulator.step({}, controls=balanced)
    assert result.conservation_residuals == {balance: 0.0} and result.consequences == ()
    assert module({}, balanced).conservation_penalty.item() == 0.0

    leaking = simulator.step({}, controls={**balanced, "junction.b": 1.0})
    assert leaking.conservation_residuals == {balance: 2.0}
    assert leaking.consequences[0].startswith("conservation_violated")
    flow = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    step = module({}, {**balanced, "junction.b": flow})
    step.total_physics_loss.backward()
    assert step.conservation_penalty.item() == pytest.approx(2.0**2 / (25 + 4 + 1)) and flow.grad < 0
    # Both ends of a wire must agree, and nothing is claimed about flows that are not given.
    torn = simulator.step({}, controls={**balanced, "junction.i": 4.0}).conservation_residuals
    assert torn == {balance: -1.0, "supply.out == junction.i": 1.0}
    assert simulator.step({}).consequences[0].startswith("conservation_undetermined")
