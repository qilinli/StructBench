"""Several case scalars through ``structbench-train``: a definition names
them, a model with ``impact_velocity_feature`` takes one input channel each,
the run record lists the names, and evaluation feeds the same values."""

import json
from dataclasses import replace

import numpy as np
import pytest
import test_transolver_train_smoke as smoke
from _cli_modules import patch_cli

NAMES = ("speed", "log_mass", "pattern_a")


def _values(case_id: str) -> tuple[float, float, float]:
    n = float(case_id.rsplit("_", 1)[1])
    kind = 0.0 if case_id.startswith("train") else 1.0
    return (100.0 + n, 0.5 * n - kind, float(int(n) % 2))


@pytest.fixture
def several(monkeypatch):
    plain = smoke._mini_spec
    monkeypatch.setattr(
        smoke,
        "_mini_spec",
        lambda ids: replace(plain(ids), case_scalars=NAMES, loading_scalar=_values),
    )


SCHEMES = {
    "tc": {"time_conditioned": True},
    "ar": {},
    "flow_map": {
        "time_conditioned": True,
        "aux_input": True,
        "flow_map": True,
        "flow_map_eval_intervals": (1, 3),
        "flow_map_canonical_interval": 3,
    },
}


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_several_case_scalars_train_record_and_evaluate(
    tmp_path, monkeypatch, several, scheme
):
    import structbench.cli.train as cli_train

    spec, data_root, out, _cfg, _tcfg, ids = smoke._run_transolver_smoke(
        tmp_path,
        impact_velocity_feature=True,
        training_steps=20,
        val_every=10,
        **SCHEMES[scheme],
    )
    assert spec.case_scalars == NAMES
    record = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert record["run"]["case_scalars"] == list(NAMES)

    patch_cli(monkeypatch, "get_benchmark", lambda name: spec)
    metrics = cli_train.evaluate(ids["val"], data_root, out, "cpu", split_name="val")
    case = ids["val"][0]
    error = metrics["cases"][case]["rollout_position_rmse"]
    assert np.isfinite(error)

    # The values reach the prediction: another case parameter, another rollout.
    moved = replace(spec, loading_scalar=lambda cid: (140.0, 3.0, 1.0))
    patch_cli(monkeypatch, "get_benchmark", lambda name: moved)
    again = cli_train.evaluate(ids["val"], data_root, out, "cpu", split_name="val")
    assert again["cases"][case]["rollout_position_rmse"] != error

    # A definition that names another count than the run was trained on does
    # not load the checkpoint.
    fewer = replace(spec, case_scalars=NAMES[:2], loading_scalar=lambda cid: (1.0, 2.0))
    patch_cli(monkeypatch, "get_benchmark", lambda name: fewer)
    with pytest.raises(RuntimeError, match="size mismatch"):
        cli_train.evaluate(ids["val"], data_root, out, "cpu", split_name="val")


def test_one_unnamed_scalar_writes_no_names(tmp_path):
    _spec, _data, out, *_ = smoke._run_transolver_smoke(
        tmp_path,
        impact_velocity_feature=True,
        time_conditioned=True,
        training_steps=10,
        val_every=10,
    )
    record = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "case_scalars" not in record["run"]


def test_named_scalars_a_model_does_not_take_are_not_recorded(tmp_path, several):
    _spec, _data, out, *_ = smoke._run_transolver_smoke(
        tmp_path, time_conditioned=True, training_steps=10, val_every=10
    )
    record = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert "case_scalars" not in record["run"]
