"""`new` scaffolds a definition from the example; `check` validates one, no solver."""

import pytest
from _datagen_fixtures import (
    ABAQUS,
    MINIMAL_PROBLEM,
    MINIMAL_TOML,
    REGISTRY,
    problem_with,
    write_definition,
)

pytest.importorskip("scipy")

from structbench.datagen import template  # noqa: E402


def _check(dataset_dir):
    return template.check_definition(dataset_dir, registry=REGISTRY)


def test_the_example_declares_its_probes_and_the_documented_defaults():
    """The scaffold is the example: what a new dataset starts from must be the
    documented contract (plan 2b)."""
    from structbench.datagen import definition

    defn = definition.load_definition(template.EXAMPLES / ABAQUS.template.example_name)
    p = defn.pilot
    assert p.contact_force_global == "reaction_force_2_reference_node"
    assert (p.increment_key, p.increment_factors) == ("dt_scale", (0.5,))
    assert (p.frame_key, p.frame_count_key, p.frame_factor) == (
        "frame_interval",
        "n_intervals",
        0.5,
    )
    assert (p.frame_tolerance, p.settling_margin) == (0.05, 0.25)
    assert defn.qoi.tolerance == (0.01, 0.01)
    # three pilot levels, so the space step can extrapolate (review finding 12)
    assert defn.levels.pilot == ("1", "2", "4") and defn.levels.production == "1"
    # acceleration is reported, not judged, and says why (plan 3a)
    assert dict(p.frame_reported) == {
        "node/acceleration": "the second time derivative of a frame-sampled "
        "explicit response; reported, not scored"
    }
    assert dict(p.accepted_reviews) == {}


def test_scaffold_writes_the_four_files_and_renames_the_dataset(tmp_path):
    written = template.scaffold(tmp_path / "my_set", "my_set", solver=ABAQUS)
    names = sorted(p.name for p in written)
    assert names == ["DATA_CARD.md", "README.md", "dataset.toml", "problem.py"]
    toml = (tmp_path / "my_set" / "dataset.toml").read_text(encoding="utf-8")
    assert 'name = "my_set"' in toml and "abaqus_conformance" not in toml


def test_scaffold_writes_lf_endings(tmp_path):
    for path in template.scaffold(tmp_path / "s", "s", solver=ABAQUS):
        assert b"\r\n" not in path.read_bytes()


def test_scaffold_refuses_a_non_empty_target(tmp_path):
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "note.txt").write_text("x")
    with pytest.raises(FileExistsError):
        template.scaffold(tmp_path / "busy", "busy", solver=ABAQUS)


def test_a_fresh_scaffold_passes_check(tmp_path):
    template.scaffold(tmp_path / "ok", "ok", solver=ABAQUS)
    assert _check(tmp_path / "ok") == []


def test_check_lists_definition_errors_instead_of_raising(tmp_path):
    ds = write_definition(tmp_path / "d", toml=MINIMAL_TOML.replace("[qoi]", "[qoi_]"))
    problems = _check(ds)
    assert len(problems) == 1 and "qoi" in problems[0]


def test_check_reports_an_unstable_deck(tmp_path):
    unstable = problem_with(
        "import time\n\n\ndef title(params):\n    return str(time.perf_counter_ns())"
    )
    ds = write_definition(tmp_path / "d", problem=unstable)
    assert any("byte-stable" in p for p in _check(ds))


HASH_ORDERED = problem_with(
    "def title(params):\n"
    '    return " ".join({"alpha", "bravo", "charlie", "delta", "echo", '
    '"foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"})'
)


def test_check_reports_a_deck_that_depends_on_hash_order(tmp_path):
    # identical within one interpreter, different in the next: the review's gap
    ds = write_definition(tmp_path / "d", problem=HASH_ORDERED)
    problems = _check(ds)
    assert any("byte-stable" in p and "hash seed" in p for p in problems)


@pytest.mark.parametrize(
    "toml, expected",
    [
        ("[dataset\nname = 'x'\n", "dataset.toml"),
        (MINIMAL_TOML.replace("L = [1.0, 2.0]", "L = [2.0, 1.0]"), "variables.L"),
        (MINIMAL_TOML.replace("L = [1.0, 2.0]", "L = 1.0"), "variables.L"),
        (
            MINIMAL_TOML.replace("[splits.train]\nn = 4", "[splits.train]"),
            "splits.train",
        ),
    ],
)
def test_check_reports_a_malformed_definition_in_a_sentence(tmp_path, toml, expected):
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert len(problems) == 1 and expected in problems[0]


def test_check_reports_a_problem_that_does_not_import(tmp_path):
    broken = "import no_such_module_xyz\n" + MINIMAL_PROBLEM
    problems = _check(write_definition(tmp_path / "d", problem=broken))
    assert len(problems) == 1
    assert "problem.py" in problems[0] and "no_such_module_xyz" in problems[0]
    unparsable = problem_with("def mesh(params:")
    problems = _check(write_definition(tmp_path / "e", problem=unparsable))
    assert len(problems) == 1 and "SyntaxError" in problems[0]


def test_check_reports_a_mesh_hook_that_raises(tmp_path):
    raising = problem_with('def mesh(params):\n    raise RuntimeError("no grid")')
    problems = _check(write_definition(tmp_path / "d", problem=raising))
    assert problems == ["problem.mesh: raised RuntimeError: no grid"]


@pytest.mark.parametrize(
    "toml, expected",
    [
        (
            MINIMAL_TOML.replace(
                'case_prefix = "TOY"', 'case_prefix = "' + "X" * 40 + '"'
            ),
            "job name",
        ),
        (MINIMAL_TOML.replace("n = 4\n", 'n = 4\nwithin = "hot"\n'), "region"),
        (
            MINIMAL_TOML.replace("E = 1000.0", "E = 1000.0\nL = 1.0"),
            "both fixed and sampled",
        ),
    ],
)
def test_check_reports_what_generate_would_refuse(tmp_path, toml, expected):
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert any(expected in p for p in problems), problems


def test_check_names_the_level_that_does_not_nest(tmp_path):
    skewed = problem_with(
        "def grid(params):\n"
        '    k = int(params.get("refine", 1))\n'
        "    return structured_quad_mesh(k, 2 * k + 1, 0.0, 1.0, 0.0, 1.0)"
    )
    ds = write_definition(tmp_path / "d", problem=skewed)
    problems = _check(ds)
    assert any("nest" in p and "2" in p for p in problems)


_BRICK = """
import numpy as np
from types import SimpleNamespace


def mesh(params):
    axis = np.linspace(0.0, 1.0, int(params.get("refine", 1)) + 1)
    x, y, z = np.meshgrid(axis * float(params["L"]), axis, axis, indexing="ij")
    coords = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    return SimpleNamespace(
        coords=coords,
        node_labels=np.arange(1, len(coords) + 1),
        element_labels=np.array([1]),
        connectivity=np.array([[1, 2, 3, 4, 5, 6, 7, 8]]),
    )


def qoi(case):
    assert case.metadata.dimension == 3
    assert case.response.node["displacement"].shape[2] == 3
    x = case.nodes.coords
    return {"length": float(x[:, 0].max() - x[:, 0].min())}
"""


_IN_3D = MINIMAL_TOML.replace("[levels]\n", '[levels]\nsymmetry = "3d"\n')


def test_check_takes_a_mesh_of_the_declared_dimension(tmp_path):
    ds = write_definition(tmp_path / "d", toml=_IN_3D, problem=problem_with(_BRICK))
    assert _check(ds) == []


@pytest.mark.parametrize(
    ("toml", "problem", "expected"),
    [
        (_IN_3D, MINIMAL_PROBLEM, "dimension 3"),
        (MINIMAL_TOML, problem_with(_BRICK), "dimension 2"),
    ],
)
def test_check_reports_a_mesh_of_another_dimension(tmp_path, toml, problem, expected):
    problems = _check(write_definition(tmp_path / "d", toml=toml, problem=problem))
    assert any("problem.mesh" in p and expected in p for p in problems), problems


def test_check_reports_an_element_on_a_node_the_mesh_lacks(tmp_path):
    stray = problem_with(
        "def mesh(params):\n"
        "    from dataclasses import replace\n"
        "    g = grid(params)\n"
        "    return replace(g, connectivity=g.connectivity + 1000)"
    )
    problems = _check(write_definition(tmp_path / "d", problem=stray))
    assert any("not a mesh of its own nodes" in p for p in problems), problems


def test_check_reports_a_solver_that_cannot_generate_data(tmp_path):
    toml = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "lsdyna"')
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert any("lsdyna" in p and "runner" in p for p in problems), problems


def test_check_reports_qoi_keys_that_differ_from_the_declaration(tmp_path):
    wrong = problem_with('def qoi(case):\n    return {"span": 1.0}')
    ds = write_definition(tmp_path / "d", problem=wrong)
    assert any("qoi" in p and "span" in p for p in _check(ds))


def test_check_takes_qoi_names_in_any_order(tmp_path):
    # every reader looks a quantity up by name; the order of the dict is not a fault
    toml = MINIMAL_TOML.replace(
        'names = ["length"]\nunits = ["m"]',
        'names = ["length", "width"]\nunits = ["m", "m"]',
    )
    assert 'names = ["length", "width"]' in toml
    reversed_ = problem_with('def qoi(case):\n    return {"width": 1.0, "length": 1.0}')
    ds = write_definition(tmp_path / "d", toml=toml, problem=reversed_)
    assert _check(ds) == []


def test_check_nests_each_level_in_the_next_finer_one(tmp_path):
    """Levels 2 and 3 both nest level 1 and not each other: checking against
    the first level alone passed a ladder converge cannot compare."""
    toml = MINIMAL_TOML.replace('pilot = ["1", "2"]', 'pilot = ["1", "2", "3"]')
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert problems == ["problem.mesh: level 3 does not nest level 2"]


def test_check_validates_the_declaration_verify_would_refuse(tmp_path):
    toml = MINIMAL_TOML.replace('discretisation = "FEM"', 'discretisation = "FEA"')
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert len(problems) == 1 and problems[0].startswith("declaration:")
    assert "FEA" in problems[0]


def test_check_names_a_fine_case_that_is_not_a_pilot(tmp_path):
    toml = MINIMAL_TOML.replace("TOY-pilot-0000", "TOY-pilot-0009")
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert len(problems) == 1 and "pilot.fine_cases" in problems[0]
    assert "TOY-pilot-0009" in problems[0] and "TOY-pilot-0000" in problems[0]


def test_check_names_an_accepted_gap_that_is_no_catalogue_row(tmp_path):
    toml = MINIMAL_TOML.replace("solver_identity_complete", "solver_identity")
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert len(problems) == 1 and "pilot.accepted_gaps" in problems[0]
    assert "'solver_identity'" in problems[0]


def test_the_check_command_exits_one_on_problems_and_zero_when_clean(tmp_path, capsys):
    template.scaffold(tmp_path / "ok", "ok", solver=ABAQUS)
    assert template.main_check([str(tmp_path / "ok")]) == 0
    bad = MINIMAL_TOML.replace("[levels]", "[lvls]")
    ds = write_definition(tmp_path / "bad", toml=bad)
    assert template.main_check([str(ds)]) == 1
    assert "levels" in capsys.readouterr().out


def test_check_names_a_preflight_id_that_breaks_the_job_name_rule(tmp_path):
    """Review finding 18: the plain ids fit, the -T suffix does not."""
    long_split = "p" * 24
    toml = (
        MINIMAL_TOML.replace("[splits.pilot]", f"[splits.{long_split}]")
        .replace('split = "pilot"', f'split = "{long_split}"')
        .replace(
            'fine_cases = ["TOY-pilot-0000"]', f'fine_cases = ["TOY-{long_split}-0000"]'
        )
        .replace("[fixed]\nE = 1000.0", "[fixed]\nE = 1000.0\ndt_scale = 0.5")
    )
    problems = _check(write_definition(tmp_path / "d", toml=toml))
    assert any("job name" in p and "T0p25" in p for p in problems), problems


def test_check_exercises_qoi_on_a_one_frame_trajectory(tmp_path):
    """Review finding 6: the preflight evaluates qoi() frame by frame."""
    problem = problem_with(
        'def qoi(case):\n    return {"length": float(case.response.time[1])}'
    )
    problems = _check(write_definition(tmp_path / "d", problem=problem))
    assert any("one-frame" in p for p in problems), problems
