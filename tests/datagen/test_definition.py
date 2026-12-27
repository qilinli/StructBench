"""The dataset definition contract (ADR-0071): dataset.toml and problem.py."""

import hashlib

import pytest
from _datagen_fixtures import (
    MINIMAL_PROBLEM,
    MINIMAL_TOML,
    REGISTRY,
    problem_with,
    write_definition,
)

from structbench.core import Solver, SolverRegistry
from structbench.datagen import definition
from structbench.solvers import default_registry


def test_a_minimal_definition_loads_every_table(definition_dir):
    d = definition.load_definition(definition_dir)
    assert (d.name, d.case_prefix, d.units, d.solver) == (
        "toy",
        "TOY",
        "t-mm-s",
        "abaqus",
    )
    assert d.variables == {"L": (1.0, 2.0), "v0": (10.0, 20.0)}
    assert [s.name for s in d.splits] == ["train", "pilot"]
    assert d.split("pilot").probe is True and d.split("train").probe is False
    assert d.levels.production == "1" and d.levels.pilot == ("1", "2")
    assert d.pilot.split == "pilot"
    assert d.pilot.accepted_gaps == ("solver_identity_complete",)
    assert d.qoi.names == ("length",) and d.qoi.units == ("m",)
    assert d.limits == {} and d.retention == definition.Retention()
    assert d.dimension == 2
    assert len(d.sha256()) == 64


@pytest.mark.parametrize(
    "drop, expected",
    [
        ("[levels]", "levels"),
        ("[pilot]", "pilot"),
        ("[qoi]", "qoi"),
        ('refine_key = "refine"', "levels.refine_key"),
        ("min_free_gb = 5.0", "pilot.min_free_gb"),
    ],
)
def test_missing_table_is_named(tmp_path, drop, expected):
    toml = MINIMAL_TOML.replace(drop, "")
    with pytest.raises(definition.DefinitionError, match=expected):
        definition.load_definition(write_definition(tmp_path / "d", toml=toml))


def test_pilot_split_must_be_an_explicit_probe(tmp_path):
    sampled = MINIMAL_TOML.replace('split = "pilot"', 'split = "train"')
    with pytest.raises(definition.DefinitionError, match="pilot.split"):
        definition.load_definition(write_definition(tmp_path / "a", toml=sampled))
    unmarked = MINIMAL_TOML.replace("probe = true\n", "")
    with pytest.raises(definition.DefinitionError, match="probe"):
        definition.load_definition(write_definition(tmp_path / "b", toml=unmarked))


def test_production_level_must_be_a_pilot_level(tmp_path):
    toml = MINIMAL_TOML.replace('production = "1"', 'production = "4"')
    with pytest.raises(definition.DefinitionError, match="levels.production"):
        definition.load_definition(write_definition(tmp_path / "d", toml=toml))


def test_refine_key_may_not_be_a_variable_or_a_constant(tmp_path):
    toml = MINIMAL_TOML.replace("E = 1000.0", "E = 1000.0\nrefine = 2")
    with pytest.raises(definition.DefinitionError, match="refine"):
        definition.load_definition(write_definition(tmp_path / "d", toml=toml))


def test_qoi_names_and_units_must_pair(tmp_path):
    toml = MINIMAL_TOML.replace('units = ["m"]', 'units = ["m", "m"]')
    with pytest.raises(definition.DefinitionError, match="qoi.units"):
        definition.load_definition(write_definition(tmp_path / "d", toml=toml))


def test_unknown_unit_label_and_solver_are_refused(tmp_path):
    bad_units = MINIMAL_TOML.replace('units = "t-mm-s"', 'units = "furlongs"')
    with pytest.raises(definition.DefinitionError, match="dataset.units"):
        definition.load_definition(write_definition(tmp_path / "u", toml=bad_units))
    bad_solver = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "ansys"')
    ds = write_definition(tmp_path / "s", toml=bad_solver)
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(ds, registry=REGISTRY)
    # Without a registry only the id's form is judged.
    assert definition.load_definition(ds).solver == "ansys"
    malformed = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "LS-DYNA"')
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(write_definition(tmp_path / "f", toml=malformed))


def test_problem_must_define_the_three_required_hooks(definition_dir):
    problem = definition.load_problem(definition_dir)
    assert callable(problem.input_deck)
    assert callable(problem.mesh) and callable(problem.qoi)
    broken = problem_with("del qoi")
    (definition_dir / "problem.py").write_bytes(broken.encode())
    with pytest.raises(definition.DefinitionError, match="qoi"):
        definition.load_problem(definition_dir)


def test_problem_hash_is_of_the_file_bytes(definition_dir):
    expected = hashlib.sha256((definition_dir / "problem.py").read_bytes()).hexdigest()
    assert definition.problem_sha256(definition_dir) == expected


def test_definition_hashes_do_not_change_with_line_endings(tmp_path):
    # a checkout's CRLF conversion must not make a definition read as another
    lf = write_definition(tmp_path / "lf")
    crlf = tmp_path / "crlf"
    crlf.mkdir()
    for name in ("dataset.toml", "problem.py"):
        (crlf / name).write_bytes((lf / name).read_bytes().replace(b"\n", b"\r\n"))
    assert (
        definition.load_definition(lf).sha256()
        == definition.load_definition(crlf).sha256()
    )
    assert definition.problem_sha256(lf) == definition.problem_sha256(crlf)


def test_malformed_toml_is_a_definition_error(tmp_path):
    ds = write_definition(tmp_path / "d", toml="[dataset\nname = 'x'\n")
    with pytest.raises(definition.DefinitionError, match="dataset.toml"):
        definition.load_definition(ds)


def test_a_problem_that_fails_to_import_is_a_definition_error(definition_dir):
    broken = "import no_such_module_xyz\n" + MINIMAL_PROBLEM
    (definition_dir / "problem.py").write_bytes(broken.encode())
    with pytest.raises(
        definition.DefinitionError, match="problem.py.*no_such_module_xyz"
    ):
        definition.load_problem(definition_dir)


DATACLASS_HEADER = (
    "from __future__ import annotations\n"
    "from dataclasses import dataclass\n"
    "\n\n"
    "@dataclass(frozen=True)\n"
    "class Measure:\n"
    "    value: float = 1.0\n"
)


def test_a_problem_that_defines_a_dataclass_loads(definition_dir):
    # dataclasses resolve string annotations through sys.modules[cls.__module__];
    # a module executed by path without being registered there cannot define one
    problem = DATACLASS_HEADER + MINIMAL_PROBLEM
    (definition_dir / "problem.py").write_bytes(problem.encode())
    module = definition.load_problem(definition_dir)
    assert module.Measure().value == 1.0


def test_a_problem_may_import_a_sibling_module(definition_dir):
    import sys

    (definition_dir / "helpers.py").write_bytes(b"SCALE = 3.0\n")
    problem = problem_with("from helpers import SCALE")
    (definition_dir / "problem.py").write_bytes(problem.encode())
    module = definition.load_problem(definition_dir)
    assert module.SCALE == 3.0
    assert str(definition_dir) not in sys.path  # the entry is removed afterwards


def test_levels_symmetry_defaults_to_axisymmetric_and_refuses_others(tmp_path):
    d = definition.load_definition(write_definition(tmp_path / "a"))
    assert d.levels.symmetry == "axisymmetric"
    planar = MINIMAL_TOML.replace(
        'refine_key = "refine"', 'refine_key = "refine"\nsymmetry = "planar"'
    )
    d = definition.load_definition(write_definition(tmp_path / "b", toml=planar))
    assert d.levels.symmetry == "planar"
    odd = MINIMAL_TOML.replace(
        'refine_key = "refine"', 'refine_key = "refine"\nsymmetry = "spherical"'
    )
    with pytest.raises(definition.DefinitionError, match="levels.symmetry"):
        definition.load_definition(write_definition(tmp_path / "c", toml=odd))


def _with_dimension(tmp_path, symmetry, dimension=None):
    toml = MINIMAL_TOML.replace(
        'refine_key = "refine"', f'refine_key = "refine"\nsymmetry = "{symmetry}"'
    )
    if dimension is not None:
        toml = toml.replace(
            'solver = "abaqus"', f'solver = "abaqus"\ndimension = {dimension}'
        )
    return write_definition(tmp_path / "d", toml=toml)


@pytest.mark.parametrize(
    "symmetry, dimension", [("axisymmetric", 2), ("planar", 2), ("3d", 3)]
)
def test_the_dimension_follows_from_the_symmetry_or_agrees_with_it(
    tmp_path, symmetry, dimension
):
    for stated in (None, dimension):
        d = definition.load_definition(_with_dimension(tmp_path, symmetry, stated))
        assert (d.levels.symmetry, d.dimension) == (symmetry, dimension)


@pytest.mark.parametrize(
    "symmetry, stated",
    [
        *[("axisymmetric", 3), ("planar", 3), ("3d", 2), ("3d", 4), ("planar", 1)],
        *[("planar", "2.0"), ("planar", '"2"'), ("planar", "true")],
    ],
)
def test_a_dimension_that_contradicts_the_symmetry_is_refused(
    tmp_path, symmetry, stated
):
    with pytest.raises(definition.DefinitionError, match="dataset.dimension"):
        definition.load_definition(_with_dimension(tmp_path, symmetry, stated))


# --- which solver databases are kept ----------------------------------------


def _with_retention(tmp_path, *lines):
    toml = MINIMAL_TOML + "\n[retention]\n" + "\n".join(lines) + "\n"
    return write_definition(tmp_path / "d", toml=toml)


@pytest.mark.parametrize("prefix", ["", "odb_"])
def test_retention_is_read_under_its_own_names_and_the_older_ones(tmp_path, prefix):
    lines = (f"{prefix}fraction = 1", f"{prefix}seed = 7", f'{prefix}cases = ["A"]')
    d = definition.load_definition(_with_retention(tmp_path, *lines))
    assert d.retention == definition.Retention(1.0, 7, ("A",))
    d = definition.load_definition(_with_retention(tmp_path, lines[1]))
    assert d.retention == definition.Retention(0.05, 7, ())


@pytest.mark.parametrize(
    "lines, says",
    [
        (("fraction = 0.5", "odb_seed = 7"), "mixes"),
        (("seed = 7", "odb_seed = 7"), "mixes"),
        (("odb_fractoin = 0.5",), "unknown keys.*odb_fractoin"),
        (('odb_fraction = "all"',), "retention.odb_fraction"),
        (("seed = 1.5",), "retention.seed"),
        (('cases = "A"',), "retention.cases"),
    ],
)
def test_a_retention_table_that_cannot_be_read_is_refused(tmp_path, lines, says):
    with pytest.raises(definition.DefinitionError, match=says):
        definition.load_definition(_with_retention(tmp_path, *lines))


def test_retention_must_be_a_table(tmp_path):
    ds = write_definition(tmp_path / "d", toml="retention = 0.5\n" + MINIMAL_TOML)
    with pytest.raises(definition.DefinitionError, match="retention"):
        definition.load_definition(ds)


# --- the solver -------------------------------------------------------------

_TOY = Solver(name="toysolver", display_name="Toy")


def test_a_registry_decides_which_solvers_a_definition_may_name(tmp_path):
    abaqus = write_definition(tmp_path / "a")
    toml = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "toysolver"')
    toy = write_definition(tmp_path / "t", toml=toml)
    registry = default_registry()
    assert definition.load_definition(abaqus, registry=registry).solver == "abaqus"
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(toy, registry=registry)
    d = definition.load_definition(toy, registry=registry.with_solver(_TOY))
    assert d.solver == "toysolver"
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(abaqus, registry=SolverRegistry())


def test_a_definition_names_its_solver_by_canonical_id(tmp_path):
    toml = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "Abaqus"')
    ds = write_definition(tmp_path / "d", toml=toml)
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(ds, registry=default_registry())


def test_a_solver_states_whether_it_is_experimental():
    notice = definition.experimental_notice(_TOY)
    assert notice is not None and "solver 'toysolver' is experimental" in notice
    assert definition.experimental_notice(default_registry().require("abaqus")) is None


# --- the preflight's probe fields (plan 2b) ---------------------------------

_FIXED_CLOCK = "[fixed]\nE = 1000.0\nframe_interval = 1.0\nn_intervals = 20"
_GAPS = 'accepted_gaps = ["solver_identity_complete"]'


def test_pilot_probe_fields_have_defaults(definition_dir):
    d = definition.load_definition(definition_dir)
    p = d.pilot
    assert (p.increment_key, p.increment_factors) == ("dt_scale", (0.5,))
    assert (p.frame_key, p.frame_count_key) == ("frame_interval", "n_intervals")
    assert (p.frame_factor, p.frame_tolerance, p.settling_margin) == (0.5, 0.05, 0.25)
    assert p.contact_force_global is None
    assert d.qoi.tolerance == (0.01,)


@pytest.mark.parametrize(
    "extra, message",
    [
        ("increment_factors = [1.0]", "increment_factors"),
        ("frame_factor = 1.0", "frame_factor"),
        ("frame_factor = 0.3", "whole number"),  # fixed.n_intervals = 20
        ("frame_factor = 0.4", "1 / 0.4"),  # 20 / 0.4 is whole, 1 / 0.4 is not
        ('frame_key = "L"', "sampled"),
        ("nonsense = 1", "unknown field"),
        ('contact_force_global = ""', "contact_force_global"),
        ("settling_margin = 1.0", "settling_margin"),
        ("frame_tolerance = 0", "frame_tolerance"),
    ],
)
def test_bad_pilot_probe_fields_are_refused(tmp_path, extra, message):
    toml = MINIMAL_TOML.replace("[fixed]\nE = 1000.0", _FIXED_CLOCK)
    toml = toml.replace(_GAPS, f"{_GAPS}\n{extra}")
    with pytest.raises(definition.DefinitionError, match=message):
        definition.load_definition(write_definition(tmp_path / "d", toml=toml))


def test_a_probe_key_may_not_be_sampled_or_pinned_by_any_split(tmp_path):
    """Review finding 3: the preflight scales the production value it finds in
    [fixed]; a split that samples, pins or points the key elsewhere -- a probe
    split included, the pilot split above all -- would make the pilots stand
    for a production that never runs that way."""
    toml = MINIMAL_TOML.replace(
        "[fixed]\nE = 1000.0", "[fixed]\nE = 1000.0\ndt_scale = 0.5"
    )
    probe_varies = toml.replace(
        "[splits.pilot]",
        "[splits.dt]\nn = 2\nseed = 7\nextra = { dt_scale = [0.25, 1.0] }\n"
        "probe = true\n\n[splits.pilot]",
    )
    with pytest.raises(definition.DefinitionError, match="dt.*sampled"):
        definition.load_definition(
            write_definition(tmp_path / "probe", toml=probe_varies)
        )
    pinned = toml.replace(
        "[splits.train]\nn = 4\nseed = 1",
        '[splits.train]\nn = 4\nseed = 1\ncategorical = { dt_scale = ["0.5"] }',
    )
    with pytest.raises(definition.DefinitionError, match=r"train.*\[fixed\]"):
        definition.load_definition(write_definition(tmp_path / "pinned", toml=pinned))
    pointed = toml.replace(
        "points = [{ L = 1.0, v0 = 10.0 }, { L = 2.0, v0 = 20.0 }]",
        "points = [{ L = 1.0, v0 = 10.0, dt_scale = 0.25 }, { L = 2.0, v0 = 20.0 }]",
    )
    with pytest.raises(definition.DefinitionError, match="pilot.*points"):
        definition.load_definition(write_definition(tmp_path / "pointed", toml=pointed))
    frame = toml.replace(
        "[splits.pilot]",
        "[splits.fr]\nn = 2\nseed = 8\n"
        'categorical = { frame_interval = ["1.0", "0.5"] }\n'
        "probe = true\n\n[splits.pilot]",
    )
    with pytest.raises(definition.DefinitionError, match="frame_interval"):
        definition.load_definition(write_definition(tmp_path / "frame", toml=frame))


def test_qoi_tolerance_is_one_positive_number_per_name(tmp_path):
    two = MINIMAL_TOML.replace(
        'units = ["m"]', 'units = ["m"]\ntolerance = [0.02, 0.02]'
    )
    with pytest.raises(definition.DefinitionError, match="qoi.tolerance"):
        definition.load_definition(write_definition(tmp_path / "d", toml=two))
    zero = MINIMAL_TOML.replace('units = ["m"]', 'units = ["m"]\ntolerance = [0.0]')
    with pytest.raises(definition.DefinitionError, match="qoi.tolerance"):
        definition.load_definition(write_definition(tmp_path / "e", toml=zero))
    one = MINIMAL_TOML.replace('units = ["m"]', 'units = ["m"]\ntolerance = [0.02]')
    d = definition.load_definition(write_definition(tmp_path / "f", toml=one))
    assert d.qoi.tolerance == (0.02,)
    odd = MINIMAL_TOML.replace('units = ["m"]', 'units = ["m"]\nextra = 1')
    with pytest.raises(definition.DefinitionError, match="unknown field"):
        definition.load_definition(write_definition(tmp_path / "g", toml=odd))


def test_contact_force_global_drops_the_global_prefix(tmp_path):
    toml = MINIMAL_TOML.replace(
        _GAPS,
        f'{_GAPS}\ncontact_force_global = "global/reaction_force_2_reference_node"',
    )
    p = definition.load_definition(write_definition(tmp_path / "d", toml=toml)).pilot
    assert p.contact_force_global == "reaction_force_2_reference_node"


# --- the dataset's declarations with their reasons (plan 3a) ----------------------


def _pilot_with(tmp_path, extra, name="d"):
    toml = MINIMAL_TOML.replace(_GAPS, f"{_GAPS}\n{extra}")
    return definition.load_definition(
        write_definition(tmp_path / name, toml=toml)
    ).pilot


def test_frame_reported_and_accepted_reviews_default_to_empty(definition_dir):
    p = definition.load_definition(definition_dir).pilot
    assert dict(p.frame_reported) == {} and dict(p.accepted_reviews) == {}


def test_frame_reported_and_accepted_reviews_carry_their_reasons(tmp_path):
    p = _pilot_with(
        tmp_path,
        'frame_reported = { "global/reaction_force" = "contact chatter", '
        '"solid/stress" = "ringing" }\n'
        'accepted_reviews = { "space.final_length" = "moves under 0.1 %" }',
    )
    assert dict(p.frame_reported) == {
        "global/reaction_force": "contact chatter",
        "solid/stress": "ringing",
    }
    assert dict(p.accepted_reviews) == {"space.final_length": "moves under 0.1 %"}


@pytest.mark.parametrize(
    "extra, message",
    [
        ('frame_reported = { "global/x" = "" }', "reason"),
        ('frame_reported = { "stress" = "why" }', "frame_reported"),
        ('frame_reported = { "global/x" = 3 }', "reason"),
        ('frame_reported = ["global/x"]', "table"),
        ('accepted_reviews = { "spaces.final_length" = "why" }', "spaces"),
        ('accepted_reviews = { "space" = "why" }', "accepted_reviews"),
        ('accepted_reviews = { "space.final_length" = " " }', "reason"),
    ],
)
def test_bad_declarations_are_refused(tmp_path, extra, message):
    with pytest.raises(definition.DefinitionError, match=message):
        _pilot_with(tmp_path, extra)


def test_the_reviewable_steps_are_the_preflights_steps():
    from structbench.datagen import preflight

    assert set(definition.REVIEWABLE_STEPS) == set(preflight.STEPS)
