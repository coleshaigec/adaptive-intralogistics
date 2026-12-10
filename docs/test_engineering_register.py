import re
from pathlib import Path


def test_p2_1b_t01_engineering_register() -> None:
    docs = Path(__file__).resolve().parent
    text = (docs / "engineering-register.md").read_text()
    entries = [line.split("|")[1:-1] for line in text.splitlines() if line.startswith("| ENG-")]
    assert [entry[0].strip() for entry in entries] == [f"ENG-{i:03}" for i in range(1, 16)]
    for entry in entries:
        assert len(entry) == 6 and all(field.strip() for field in entry)
    assert re.search(r"\| ID \| Category \| Status \|.+\| Resolution criterion \|", text)
    assert "docs/engineering-register.md" in (docs.parent / "AGENTS.md").read_text()
    assert "(engineering-register.md)" in (docs / "README.md").read_text()
