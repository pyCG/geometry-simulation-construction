import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the fesolver package of this folder

# Public repository: this test drives the coupon calibration study (stage 03 Material calibration), whose scripts and
# laboratory data are not in this repository yet.
collect_ignore = ["test_bending_shift.py"]

# Public repository: tests that read the laboratory curves of the coupons, the ATENA reference results or the coupon
# calibration study are skipped here; that data is not published.
_UNPUBLISHED_DATA = {
    "test_analytical.py::test_ack_identification_consistent",
    "test_curves.py::test_a_built_in_curve_leaves_the_list_and_comes_back",
    "test_curves.py::test_names_and_axis_titles_are_kept",
    "test_curves.py::test_removing_a_run_moves_exactly_its_files",
    "test_curves.py::test_the_coupon_groups_bring_their_tests_and_the_mean",
    "test_curves.py::test_the_user_defines_the_groups",
    "test_moment_curvature.py::test_coupon_page_follows_the_fields_and_compares_with_the_tests",
    "test_wb10view.py::test_listing_curve_and_step",
}


def pytest_collection_modifyitems(config, items):
    import pytest
    for item in items:
        key = item.nodeid.split("tests/")[-1].split("[")[0]
        if key in _UNPUBLISHED_DATA:
            item.add_marker(pytest.mark.skip(reason="needs laboratory or ATENA reference data that is not published"))
