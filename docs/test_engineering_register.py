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
    assert re.findall(r"^\| (ENG-\d+) \|", register, re.M) == [f"ENG-{i:03}" for i in range(1, 22)]
    assert re.search(r"ENG-012.*finite workforce", register)
    assert re.search(r"ENG-013.*Resolved.*T07", register)
    assert re.search(r"ENG-017.*Open", register)
