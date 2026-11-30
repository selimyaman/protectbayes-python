"""Execute the code that readers see, using the installed package."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
language = sys.argv[1]
for slug in ("protect-two-predictors", "poisson-exposure"):
    page = (root / "docs" / f"{slug}.md").read_text(encoding="utf-8")
    section = page.split("## Fit and check\n", 1)[1]
    (code,) = re.findall(rf"^```{language}\n(.*?)^```$", section, re.M | re.S)
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / ("example.py" if language == "python" else "example.R")
        script.write_text(code, encoding="utf-8")
        command = [sys.executable, "-I"] if language == "python" else ["Rscript"]
        subprocess.run([*command, str(script)], cwd=directory, check=True)
