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
