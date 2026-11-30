import os

# Public repository: these tests read the stored guided search of the default floor, output/Slab_Comparison/family.csv and
# family_w.npy. The output folder is not published; `python scripts/slab_guided.py` with the default inputs writes it (see the
# README), and then the tests run.
FAMILY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "Slab_Comparison", "family.csv")
_NEEDS_SEARCH = {
    "test_slab_app.py::test_init_is_valid_json_and_holds_every_tab",
    "test_slab_app.py::test_the_design_moment_by_hand",
    "test_slab_app.py::test_a_design_by_its_inputs_and_by_its_row_is_the_same",
    "test_slab_app.py::test_a_clicked_row_stays_the_same_design_everywhere",
    "test_slab_app.py::test_the_deflection_table_gives_the_deflection_of_the_curves",
    "test_slab_app.py::test_above_the_curve_is_inf_and_not_equivalent",
    "test_slab_app.py::test_equivalence_by_hand",
    "test_slab_app.py::test_a_combination_not_stored_names_the_reason",
    "test_slab_app.py::test_rc_scene_and_comparison_with_a_selected_design",
    "test_slab_app.py::test_manufacture_is_the_module_of_the_finder",
    "test_slab_app.py::test_inputs_apply_at_once_and_reset",
    "test_slab_app.py::test_a_new_load_applies_without_a_search_and_a_new_span_asks_for_one",
}


def pytest_collection_modifyitems(config, items):
    import pytest
    if os.path.exists(FAMILY):
        return
    for item in items:
        key = item.nodeid.split("tests/")[-1].split("[")[0]
        if key in _NEEDS_SEARCH:
            item.add_marker(pytest.mark.skip(reason="needs the stored search output/Slab_Comparison/family.csv (run scripts/slab_guided.py with the default inputs)"))
