"""End-to-end soundness regression tests for `reaction_stoichiometry`: exact Wegscheider, overflow/UNKNOWN, stdlib, and scoring.
Inputs: `.arc` sources verified via `arche.verify`/`arche.certify`/`arche.certify_batch`/`score_verification`; outputs: pytest assertions."""

from __future__ import annotations

from pathlib import Path

import arche
from arche.scoring import score_verification

STDLIB_DIR = Path(__file__).resolve().parents[1] / "stdlib"


def test_hb1_exact_symbolic_wegscheider_no_tolerance_bypass() -> None:
    """HB-1 regression: symbolic and transcendental Wegscheider cycles reject 1e-12 violations and accept exact identities."""
    broken_exp0 = """
network BrokenExp0 {
    species A, B, C;
    rxn r1: A <-> B [kf = 2 * exp(0) * 1 s^-1, kr = 1 s^-1];
    rxn r2: B <-> C [kf = 2 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 1 s^-1, kr = 4.000000000001 s^-1];
    require: detailed_balance;
}
"""
    cert = arche.certify(broken_exp0)
    assert not cert.passed
    assert any(c.message.startswith("refuted:") for c in cert.certificates)

    valid_param = """
network ParametricBalanced {
    species A, B, C;
    params: u: 1;
    rxn r1: A <-> B [kf = (1 + u^2) * 1 s^-1, kr = 1 s^-1];
    rxn r2: B <-> C [kf = 2 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 1 s^-1, kr = (2 + 2 * u^2) * 1 s^-1];
    require: detailed_balance;
}
"""
    assert arche.certify(valid_param).passed

    broken_param = valid_param.replace("(2 + 2 * u^2)", "(2 + 2 * u^2 + 2e-12)")
    cert_broken = arche.certify(broken_param)
    assert not cert_broken.passed
    assert any(c.message.startswith("refuted:") for c in cert_broken.certificates)


def test_hb2_hb4_overflow_lossy_literal_and_transcendental_positivity() -> None:
    """HB-2 & HB-4 regression: i128 overflow, >53-bit lossy literals, and f64-flipped sin(>pi) return conservative UNKNOWN."""
    probes = [
        """
network LongDec {
    species A, B, C;
    rxn r1: A <-> B [kf = 2 s^-1, kr = 1 s^-1];
    rxn r2: B <-> C [kf = 2 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 1 s^-1, kr = 4.000000000000000000000000000000000000001 s^-1];
    require: detailed_balance;
}
""",
        """
network BigOverflow {
    species A, B, C;
    rxn r1: A <-> B [kf = 1e20 s^-1, kr = 1 s^-1];
    rxn r2: B <-> C [kf = 1e20 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 1 s^-1, kr = 1.000000000000000001e40 s^-1];
    require: detailed_balance;
}
""",
        """
network SinAbovePi {
    species A, B;
    rxn r1: A <-> B [kf = sin(3.1415926535897933) * 1 s^-1, kr = 1 s^-1];
    require: detailed_balance;
}
""",
        """
fn sneaky_sin() -> s^-1 { sin(3.1415926535897933) * 1 s^-1 }
network FnSinAbovePi {
    species A, B;
    rxn r1: A <-> B [kf = sneaky_sin(), kr = 1 s^-1];
    require: detailed_balance;
}
""",
    ]
    for src in probes:
        cert = arche.certify(src)
        assert not cert.passed
        assert cert.report["status"] == "Conditional"
        assert any(ob["kind"] == "StoichiometryUnknown" for ob in cert.report["obligations"])
        assert any(c.message.startswith("undecided:") for c in cert.certificates)


def test_hb3_f1_smuggling_nuclear_charge_and_dblock_unknown() -> None:
    """HB-3 & F-1 regression: two-sided exchange rejected E0009, H^2+ rejected E0015, d-block graph returns UNKNOWN."""
    two_sided_ex = """
network ExchSmuggle {
    species H2O = H2O, CO2 = CO2;
    exchange fake: H2O -> CO2;
    require: element_balance, charge_balance, detailed_balance;
}
"""
    rep_ex = arche.verify(two_sided_ex)
    assert rep_ex["status"] == "Rejected"
    assert {d["error"]["code"] for d in rep_ex["diagnostics"]} == {"E0009"}

    stripped_ion = "molecule BadH2Plus { formula: H; charge: +2; }"
    rep_ion = arche.verify(stripped_ion)
    assert rep_ion["status"] == "Rejected"
    assert {d["error"]["code"] for d in rep_ion["diagnostics"]} == {"E0015"}

    dblock = """
molecule IronHydride {
    atom Fe1: Fe, H1: H, H2: H;
    bond Fe1 - H1 : 1, Fe1 - H2 : 1;
}
"""
    cert_fe = arche.certify(dblock)
    assert not cert_fe.passed
    assert cert_fe.report["status"] == "Conditional"
    assert cert_fe.certificates[0].message.startswith("undecided:")


def test_equivalence_unit_rescaling_and_stdlib_chemistry_import() -> None:
    """Equivalence invariance: unit-rescaled/reversed Wegscheider and stdlib/chemistry/stoichiometry.arc imports pass."""
    rescaled = """
network RescaledCycle {
    species A, B, C;
    rxn r1: B <-> A [kf = 60 min^-1, kr = 120 min^-1];
    rxn r2: B <-> C [kf = 2 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 3600 h^-1, kr = 4 s^-1];
    require: detailed_balance;
}
"""
    assert arche.certify(rescaled).passed

    combustion = """
import chemistry::stoichiometry;
network MethaneCombustion {
    species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;
    rxn burn: CH4 + 2 O2 -> CO2 + 2 H2O;
    require: element_balance, charge_balance;
}
"""
    rep = arche.verify(combustion, search_paths=[STDLIB_DIR])
    assert rep["status"] == "Verified", rep["diagnostics"]
    assert len(rep["reaction_networks"]) == 1
    assert rep["reaction_networks"][0]["stoichiometry_matrix"] == [
        [[-1, 1]],
        [[-2, 1]],
        [[1, 1]],
        [[2, 1]],
    ]


def test_certify_batch_alignment_and_stoichiometry_scoring() -> None:
    """Batch certification preserves exact StoichiometryUnknown slots and scoring classifies E0015/E0016."""
    ok_src = "molecule GoodWater { formula: H2O; atom O1: O, H1: H, H2: H; bond O1-H1:1, O1-H2:1; }"
    bad_val = "molecule BadC { atom C1: C, H1: H, H2: H, H3: H, H4: H, H5: H; bond C1-H1:1, C1-H2:1, C1-H3:1, C1-H4:1, C1-H5:1; }"
    bad_db = """
network BadDB {
    species A, B, C;
    rxn r1: A <-> B [kf = 2 s^-1, kr = 1 s^-1];
    rxn r2: B <-> C [kf = 2 s^-1, kr = 1 s^-1];
    rxn r3: C <-> A [kf = 1 s^-1, kr = 1 s^-1];
    require: detailed_balance;
}
"""
    unk_fe = "molecule UnkFe { atom Fe1: Fe; }"
    batch = arche.certify_batch([ok_src, bad_val, bad_db, unk_fe])
    assert [c.passed for c in batch] == [True, False, False, False]
    assert batch[3].certificates[0].message.startswith("undecided:")

    sig_val = score_verification(batch[1].report)
    assert sig_val.breakdown["conservation"] > 0.0
    assert any(p.code == "E0015" for p in sig_val.span_penalties)

    sig_db = score_verification(batch[2].report)
    assert sig_db.breakdown["regime"] > 0.0
    assert any(p.code == "E0016" for p in sig_db.span_penalties)
