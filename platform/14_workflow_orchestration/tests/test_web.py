"""The web page of the run: built, self-contained, one data file per design, and (where Chrome is installed) it renders,
in one view and in the comparison 2x2."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

CHROME = next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome") or "",
                           shutil.which("chromium") or "") if c and Path(c).exists()), None)


def _web(tiny_run):
    out, _ = tiny_run
    return out / "tiny" / "web"


def test_page_and_design_files(tiny_run):
    web = _web(tiny_run)
    html = (web / "index.html").read_text()
    assert "vtkGenericRenderWindow" in html and '"designs":' in html and "https://" not in html.split("<script>")[0]
    run = json.loads(html.split("const RUN = ", 1)[1].split(";\nconst $", 1)[0])
    files = sorted((web / "designs").glob("*.js"))
    assert len(files) == len(run["designs"]) >= 4
    d = json.loads(files[0].read_text()[len("window.WBLOAD("):-3])
    assert d["w"][0] == 0.0 and d["F"][0] == 0.0                              # the unloaded state first


@pytest.mark.skipif(CHROME is None, reason="no Chrome for a headless render")
@pytest.mark.parametrize("mode", ["one", "compare"])
def test_page_renders(tiny_run, tmp_path, mode):
    web = _web(tiny_run)
    ids = [p.stem for p in sorted((web / "designs").glob("*.js"))]
    hash_ = f"#design={ids[0]}" if mode == "one" else f"#compare={','.join(ids[:4])}"
    png = tmp_path / "v.png"
    subprocess.run([CHROME, "--headless=new", "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars",
                    "--window-size=1800,1100", "--virtual-time-budget=25000", f"--screenshot={png}", (web / "index.html").as_uri() + hash_],
                   capture_output=True, timeout=180)
    import matplotlib.image as mpimg
    im = mpimg.imread(png)[80:1000, 450:1400, :3]                           # the 3-D views
    assert (im.std(axis=(0, 1)) > 0.05).any(), "the 3-D view is blank"
