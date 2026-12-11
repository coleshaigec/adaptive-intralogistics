import re
from pathlib import Path


def test_p2_1b_t01_engineering_register() -> None:
    docs = Path(__file__).resolve().parent
    text = (docs / "engineering-register.md").read_text()
    entries = [line.split("|")[1:-1] for line in text.splitlines() if line.startswith("| ENG-")]
    assert [entry[0].strip() for entry in entries[:15]] == [f"ENG-{i:03}" for i in range(1, 16)]
    for entry in entries:
        assert len(entry) == 6 and all(field.strip() for field in entry)
    assert re.search(r"\| ID \| Category \| Status \|.+\| Resolution criterion \|", text)
    assert "docs/engineering-register.md" in (docs.parent / "AGENTS.md").read_text()
    assert "(engineering-register.md)" in (docs / "README.md").read_text()

def test_p2_1c_t01_register_maintenance() -> None:
    test_p2_1b_t01_engineering_register()
    register = Path(__file__).with_name("engineering-register.md").read_text()
    rows = [line.split("|")[1:-1] for line in register.splitlines() if line.startswith("| ENG-")]
    assert [row[0].strip() for row in rows] [:19] == [f"ENG-{i:03}" for i in range(1, 20)]
    for _, _, status, _, target, criterion in rows:
        assert target.strip() and len(criterion.strip()) > 15
        if status.strip().startswith("Resolved"):
            assert re.search(r"T\d+", status)
    for term in ("Recorder-local", "stochastic behavioral", "realized intervals", "query volumes"):
        assert term in register


def test_p2_3a_t17_model_documentation() -> None:
    docs = Path(__file__).resolve().parent
    model = (docs / "models" / "pedestrian-dynamics.md").read_text()
    boundaries = [0, 10, 120, 125, 135, 140, 240, 245, 270, 275, 360, 365, 375, 380, 470, 480]
    from itertools import pairwise

    assert all(f"| {a} | {b} |" in model for a, b in pairwise(boundaries))
    for required in (
        r"\sum_i n_i", "S_i", "p_{ij}", "1/1800", "1/60", "1/3600",
        "0.85", "0.95", "0.98", "reference participation",
        r"\pi Q=0", r"\pi c=1", "1/120", "(0.7,1.6)",
        r"\lambda_{ij}", r"\bar\Lambda", r"\Lambda/\bar\Lambda",
        "pedestrian.modulation", "pedestrian.candidates", "pedestrian.acceptance",
        "pedestrian.origin", "pedestrian.destination", r"\operatorname{Triangular}",
        r"\dot x", "unbounded", "stragglers", "phenomenological",
        "synthetic", "calibration", "ENG-017",
    ):
        assert required in model
    assert "(models/pedestrian-dynamics.md)" in (docs / "README.md").read_text()
    register = (docs / "engineering-register.md").read_text()
    assert re.findall(r"^\| (ENG-\d+) \|", register, re.M)[:21] == [f"ENG-{i:03}" for i in range(1, 22)]
    assert re.search(r"ENG-012.*finite workforce", register)
    assert re.search(r"ENG-013.*Resolved.*T07", register)
    assert re.search(r"ENG-017.*(Open|Resolved in P2.3b)", register)



def test_p2_3b_t01_preserve_register_and_model() -> None:
    test_p2_3a_t17_model_documentation()
    docs = Path(__file__).resolve().parent
    text = (docs / "engineering-register.md").read_text()
    ids = re.findall(r"^\| (ENG-\d+) \|", text, re.M)
    assert ids[:23] == [f"ENG-{i:03}" for i in range(1, 24)]
    assert "917 of 19,195" in text and "straggler recovery" in text
    assert "walking speeds, pauses and crossing exposure" in text
    assert "preserve approved thinning" in text.lower()


def test_p2_3b_t22_complete_pdmp_model() -> None:
    test_p2_3a_t17_model_documentation()
    model = (Path(__file__).resolve().parent / "models" / "pedestrian-dynamics.md").read_text()
    for item in (
        "X_p(t)", "0.08166666666666667", "0.7^4/15", "0.075", "8/9", "1/9",
        r"\operatorname{Exp}(q_{\rm resume})", r"10^{-9}", "absolute behavioral deadline",
        "behavioral token", "trajectory generation", "precedence 10", "precedence 20",
        "pedestrian.walking_speed", "pedestrian.walking_behavior", "pedestrian.pause_duration",
        "censored", "workforce table v1", "recorded realized interval", "endpoint disk",
        "touching intervals", "specialized labor assignments", "empirical validation",
        "crossing unavailability",
    ):
        assert item in model
