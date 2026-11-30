"""Checks of the LCA coefficients of the slab comparison (moved here with slab_lca from the RC checks of 12_MDO/tests/test_slab_rc.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import slab_lca  # noqa: E402


def test_lca_textile_matches_hand():
    fibre, resin = slab_lca.textile_masses()
    assert abs(fibre - 0.315) < 0.001 and 0.1 < resin < 0.25


def test_lca_bands_are_ordered():
    for f in (slab_lca.lc3_gwp_m3, slab_lca.textile_gwp_m2):
        assert f("low") <= f("central") <= f("high")


def test_the_report_is_the_one_of_the_model(tmp_path):
    """lca_report.md in this folder is what write_report gives for lca_model.yaml now."""
    text = slab_lca.write_report(str(tmp_path / "lca_report.md"))
    with open(slab_lca.REPORT_PATH, encoding="utf8") as fh:
        assert fh.read() == text
