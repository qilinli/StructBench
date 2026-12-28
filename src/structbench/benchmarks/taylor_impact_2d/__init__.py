"""v0.1 Taylor 2D impact benchmark (ADR-0019)."""

from ...datasets.canonical import CaseTrajectory
from ...eval.sensitivity import GradientFamily, QoiNoise, free_flight_seed
from ..registry import BenchmarkSpec
from ..results import BaselineResult
from .benchmark import (
    ALL_BENCHMARK_CASES,
    AUX_FIELD,
    HELD_ASIDE,
    QOIS,
    TEST_EXTRAP,
    TEST_INTERP,
    TRAIN,
    VAL,
    WALL_NODE_SPACING_MM,
    WALL_NODE_TYPE,
    WALL_SPAN_MM,
    WALL_X_MM,
    case_parameters,
    native_mesh_transform,
    wall_distance_feature,
)
from .card import CARD

#: Official baseline results (ADR-0033). Transcribed from the ``mean`` blocks of
#: the blessed run's held-out ``metrics-{test_interp,test_extrap}.json`` at 4
#: significant figures; full precision, per-case numbers and the seed spread stay
#: in the run directory. ``val`` selects the checkpoint, so it is not a number to
#: beat and is omitted here.
#:
#: SCHEME MATRIX EXTENSION (2026-08-27, maintainer-directed in-session): like
#: DeformingPlate, this benchmark now tables one row per family x prediction
#: scheme where a run exists — the autoregressive Transolver row joins the
#: time-conditioned one because the scheme axis (ADR-0054) is itself a finding.
#: The AR run predates ADR-0055, so its relative-L2 and QoI values were
#: recomputed from the run's saved rollout ``.npz`` files with the exact
#: evaluator recipe (frame-0-referenced displacement, kinematic keep-mask,
#: pooled rel-L2), validated by reproducing the time-conditioned runs' stored
#: rel-L2 to 4 s.f.; its RMSE/one-step values are transcribed from the run's
#: ``metrics-*.json`` as usual. Extended 2026-08-28 with the GeoFLARE
#: autoregressive row (same rescore provenance, same ADR-0049 fleet);
#: GeoFLARE has no time-conditioned run on this benchmark yet, so its
#: matrix cell stays empty.
RESULTS: tuple[BaselineResult, ...] = (
    BaselineResult(
        family="mgn",
        label="MGN",
        scheme="autoregressive",
        reference=(
            "Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., & Battaglia, P. W. "
            "(2021). Learning Mesh-Based Simulation with Graph Networks. *ICLR*. "
            "https://arxiv.org/abs/2010.03409"
        ),
        provisional=True,
        run_commit="d838606",
        run_date="2026-08-16",
        metrics={
            "test_interp": {
                "prop_closure_ratio": 508.8,
                "prop_error_growth": 0.02500,
                "rollout_rel_l2_disp": 0.2157,
                "rollout_rel_l2_aux": 0.3456,
                "rollout_pos_rmse_mm": 2.272,
                "rollout_vm_rmse_mpa": 55.79,
                "one_step_pos_rmse_mm": 0.004279,
                "one_step_vm_rmse_mpa": 31.32,
                "qoi_final_length_mae_mm": 9.108,
                "qoi_mushroom_width_mae_mm": 6.097,
                "qoi_peak_vm_mae_mpa": 3.639,
                "qoi_t_peak_vm_mae_ms": 0.001335,
            },
            "test_extrap": {
                "prop_closure_ratio": 721.0,
                "prop_error_growth": 0.02485,
                "rollout_rel_l2_disp": 0.3233,
                "rollout_rel_l2_aux": 0.4327,
                "rollout_pos_rmse_mm": 4.313,
                "rollout_vm_rmse_mpa": 75.08,
                "one_step_pos_rmse_mm": 0.005979,
                "one_step_vm_rmse_mpa": 36.08,
                "qoi_final_length_mae_mm": 14.06,
                "qoi_mushroom_width_mae_mm": 6.482,
                "qoi_peak_vm_mae_mpa": 6.766,
                "qoi_t_peak_vm_mae_ms": 0.1087,
            },
        },
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.09531},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.1874},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.2145},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.3136},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.2583},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.2248},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.4009},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.3123},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.2569},
        },
        notes=(
            "Native MeshGraphNets (ADR-0047 baseline, ADR-0049 repair): "
            "autoregressive next-step on the SPH particle set as a mesh, "
            "val-selected model-best-066000.pt, seed 1 of the s1-s2 pair, run "
            "taylor-mgn-base-s1. PROVISIONAL (ADR-0044/0045): not validated "
            "against a published Taylor-MGN number. On Taylor it TRAILS the CGN "
            "baseline (rollout position 2.27 vs 1.27 mm on test_interp; "
            "displacement relative L2 0.22 vs 0.13) - the known MGN-on-Taylor "
            "difficulty (large mesh stretch, noise-scale sensitivity; ADR-0047). "
            "Pooled relative L2 headline (ADR-0055) from the 2026-08-16 re-eval. "
            "PROPERTIES (2026-12-27, ADR-0033 note): from a --deterministic "
            "re-evaluation of the registered checkpoint (SHA-256 acafbfcd4aa2..., "
            "the run's manifest) on an NVIDIA RTX PRO 6000 Blackwell, torch "
            "2.12.1+cu130, code 00ca5c9. That evaluation reads displacement "
            "relative L2 0.2124 and von Mises 0.3278 on test_interp, 0.3230 and "
            "0.4342 on test_extrap, beside the registered figures, which stand. "
            "Eight default GPU evaluations of the same checkpoint span 0.2176 "
            "to 0.2226 on test_interp displacement."
        ),
    ),
    BaselineResult(
        family="cgn",
        label="CGN",
        scheme="autoregressive",
        reference=(
            "Li, Q., Wang, Z., Li, L., Hao, H., Chen, W., & Shao, Y. (2023). "
            "Machine learning prediction of structural dynamic responses using "
            "graph neural networks. *Computers & Structures*, 289, 107188. "
            "https://doi.org/10.1016/j.compstruc.2023.107188"
        ),
        run_commit="7be9d4b",
        run_date="2026-07-08",
        metrics={
            "test_interp": {
                "prop_closure_ratio": 382.3,
                "prop_error_growth": 0.02501,
                "rollout_rel_l2_disp": 0.1299,
                "rollout_rel_l2_aux": 0.3223,
                "rollout_pos_rmse_mm": 1.274,
                "rollout_vm_rmse_mpa": 52.57,
                "one_step_pos_rmse_mm": 0.003244,
                "one_step_vm_rmse_mpa": 36.09,
                "qoi_final_length_mae_mm": 3.083,
                "qoi_mushroom_width_mae_mm": 4.754,
                "qoi_peak_vm_mae_mpa": 2.865,
                "qoi_t_peak_vm_mae_ms": 0.003993,
            },
            "test_extrap": {
                "prop_closure_ratio": 1643.0,
                "prop_error_growth": 0.02438,
                "rollout_rel_l2_disp": 0.5547,
                "rollout_rel_l2_aux": 0.4531,
                "rollout_pos_rmse_mm": 7.645,
                "rollout_vm_rmse_mpa": 79.46,
                "one_step_pos_rmse_mm": 0.004649,
                "one_step_vm_rmse_mpa": 40.43,
                "qoi_final_length_mae_mm": 3.198,
                "qoi_mushroom_width_mae_mm": 11.59,
                "qoi_peak_vm_mae_mpa": 19.21,
                "qoi_t_peak_vm_mae_ms": 0.2293,
            },
            # ADR-0076: the gradient family (metrics-gradient.json's `metrics`
            # block, the scored sets). A quantity with no judged value carries
            # its counts only.
            "gradient": {
                "gradient_rel_l2_final_length": 2.506,
                "gradient_sign_final_length": 0.7778,
                "gradient_floor_final_length": 1.265,
                "gradient_n_judged_final_length": 9.0,
                "gradient_n_reported_final_length": 0.0,
                "gradient_rel_l2_mushroom_width": 2.384,
                "gradient_sign_mushroom_width": 0.3333,
                "gradient_floor_mushroom_width": 1.786,
                "gradient_n_judged_mushroom_width": 9.0,
                "gradient_n_reported_mushroom_width": 0.0,
                "gradient_n_judged_peak_von_mises": 0.0,
                "gradient_n_reported_peak_von_mises": 9.0,
                "gradient_n_judged_t_peak_von_mises": 0.0,
                "gradient_n_reported_t_peak_von_mises": 9.0,
            },
        },
        checkpoint="https://huggingface.co/StructBench/taylor-impact-2d/resolve/v0.4.0/cgn-7be9d4b/model-best-096000.pt",
        checkpoint_sha256=(
            "4950d798a774be111d7096a16a112d38385d44e7832c7577bb1fa82eb7b76060"
        ),
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.1718},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.07959},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.09916},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.2181},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.1173},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.09723},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.6915},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.5303},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.4437},
        },
        notes=(
            "Single-scale CGN (ADR-0034) on the ADR-0028 recipe at 100k steps, "
            "seed 1 of the s0-s3 fleet; val-selected checkpoint "
            "model-best-096000.pt (96k), one A100-80GB, ~22.4 h. s1 is the best "
            "von Mises seed (lowest rollout aux RMSE on val and test_interp) and "
            "the seed behind the published qualitative rollouts; on rollout "
            "position it is the best of four on test_interp and the most "
            "conservative (highest) on test_extrap. Extrapolation to 200 m/s is "
            "the benchmark's honest failure mode: rollout position degrades ~6x "
            "against test_interp. Relative L2 (rollout_rel_l2_disp/aux) is the "
            "pooled space+time headline (ADR-0055), added 2026-08-16 from a "
            "re-eval on this checkpoint; RMSE reproduced to <1%, so the blessed "
            "RMSE/QoI values above are unchanged. Gradient family (ADR-0076), "
            "run 2026-11-10 on this checkpoint at steps of 1 and 2 m/s: the "
            "sensitivities are worse than predicting none (relative L2 above "
            "2 on final length and mushroom width), and the model's own floor "
            "(the disagreement of its two step sizes) exceeds 1, so its "
            "finite differences are not resolved at these steps; no "
            "stress-quantity value is "
            "judged (their reference errors exceed half the sensitivity)."
        ),
    ),
    BaselineResult(
        family="transolver",
        label="Transolver",
        scheme="autoregressive",
        reference=(
            "Wu, H., Luo, H., Wang, H., Wang, J., & Long, M. (2024). Transolver: "
            "A Fast Transformer Solver for PDEs on General Geometries. *ICML*. "
            "https://arxiv.org/abs/2402.02366"
        ),
        provisional=True,
        run_commit="6d65193",
        run_date="2026-08-13",
        metrics={
            "test_interp": {
                "prop_closure_ratio": 68.45,
                "prop_error_growth": 0.01134,
                "rollout_rel_l2_disp": 0.02133,
                "rollout_rel_l2_aux": 0.2211,
                "rollout_pos_rmse_mm": 0.2151,
                "rollout_vm_rmse_mpa": 33.83,
                "one_step_pos_rmse_mm": 0.003359,
                "one_step_vm_rmse_mpa": 27.57,
                "qoi_final_length_mae_mm": 0.5749,
                "qoi_mushroom_width_mae_mm": 0.7686,
                "qoi_peak_vm_mae_mpa": 1.110,
                "qoi_t_peak_vm_mae_ms": 0.003666,
            },
            "test_extrap": {
                "prop_closure_ratio": 109.8,
                "prop_error_growth": 0.02402,
                "rollout_rel_l2_disp": 0.04184,
                "rollout_rel_l2_aux": 0.1959,
                "rollout_pos_rmse_mm": 0.5633,
                "rollout_vm_rmse_mpa": 34.81,
                "one_step_pos_rmse_mm": 0.005111,
                "one_step_vm_rmse_mpa": 33.76,
                "qoi_final_length_mae_mm": 2.156,
                "qoi_mushroom_width_mae_mm": 3.579,
                "qoi_peak_vm_mae_mpa": 1.908,
                "qoi_t_peak_vm_mae_ms": 0.008655,
            },
            # ADR-0076: the gradient family (metrics-gradient.json's `metrics`
            # block, the scored sets). A quantity with no judged value carries
            # its counts only.
            "gradient": {
                "gradient_rel_l2_final_length": 0.3832,
                "gradient_sign_final_length": 1.0,
                "gradient_floor_final_length": 0.0279,
                "gradient_n_judged_final_length": 9.0,
                "gradient_n_reported_final_length": 0.0,
                "gradient_rel_l2_mushroom_width": 0.4657,
                "gradient_sign_mushroom_width": 1.0,
                "gradient_floor_mushroom_width": 0.0404,
                "gradient_n_judged_mushroom_width": 9.0,
                "gradient_n_reported_mushroom_width": 0.0,
                "gradient_n_judged_peak_von_mises": 0.0,
                "gradient_n_reported_peak_von_mises": 9.0,
                "gradient_n_judged_t_peak_von_mises": 0.0,
                "gradient_n_reported_t_peak_von_mises": 9.0,
            },
        },
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.03826},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.03452},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.02293},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.01695},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.00832},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.006976},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.05493},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.03088},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.0397},
        },
        notes=(
            "Native autoregressive Transolver under the ADR-0049 repaired "
            "recipe (velocity history + working-frame training noise): the "
            "hidden_dim-256 'big' arm of the ADR-0049 tuning round, run "
            "taylor-transolver-n02-vh-big-adr0049, 100k steps - budget-matched "
            "to the time-conditioned row - val-selected model-best-084000.pt, "
            "single seed. Selected as the AR representative on val displacement "
            "relative L2 (0.0103, vs 0.0129 base-vh / 0.0160 vh-250k / 0.0617 "
            "pre-repair ADR-0047; rescored 2026-08-27). Standing: the "
            "time-conditioned Transolver wins both FIELDS ~2x (displacement "
            "relative L2 0.0213 vs 0.0094 interp, 0.0418 vs 0.0164 extrap; von "
            "Mises 0.221 vs 0.175) - the reverse of DeformingPlate, where "
            "displacement ties and AR wins the vm field - but AR wins the "
            "peak-vm QoI ~2x (1.11 vs 2.16 MPa interp), and systematically: in "
            "the seed-matched budget-matched paired check (base-vh arm vs "
            "tc-s1) AR is better on 6/6 interp cases. Rollout dynamics preserve "
            "the stress extreme that time-conditioning smooths, while TC wins "
            "the geometric QoIs (mushroom width 0.77 vs 0.35 mm). PROVISIONAL "
            "(ADR-0044/0046), single seed. Relative-L2/QoI values recomputed "
            "2026-08-27 from the run's saved rollouts under the exact evaluator "
            "recipe (see module header); pooled relative L2 headline "
            "(ADR-0055). Gradient family (ADR-0076), run 2026-11-11 on this "
            "checkpoint at steps of 1 and 2 m/s (CPU): the sensitivities of "
            "final length and mushroom width have the right sign on all nine "
            "judged values, with relative L2 0.38 and 0.47, and the model's "
            "own floor (the disagreement of its two step sizes) is 0.03 and "
            "0.04, so its finite differences are resolved at these steps; no "
            "stress-quantity value is judged (their reference errors exceed "
            "half the sensitivity)."
        ),
    ),
    BaselineResult(
        family="transolver",
        label="Transolver",
        scheme="time-conditioned",
        reference=(
            "Wu, H., Luo, H., Wang, H., Wang, J., & Long, M. (2024). Transolver: "
            "A Fast Transformer Solver for PDEs on General Geometries. *ICML*. "
            "https://arxiv.org/abs/2402.02366"
        ),
        provisional=True,
        run_commit="59d5786",
        run_date="2026-08-16",
        metrics={
            "test_interp": {
                "prop_error_growth": 0.006858,
                "rollout_rel_l2_disp": 0.009383,
                "rollout_rel_l2_aux": 0.1749,
                "rollout_pos_rmse_mm": 0.1043,
                "rollout_vm_rmse_mpa": 28.56,
                "qoi_final_length_mae_mm": 0.5557,
                "qoi_mushroom_width_mae_mm": 0.3532,
                "qoi_peak_vm_mae_mpa": 2.164,
                "qoi_t_peak_vm_mae_ms": 0.001986,
            },
            "test_extrap": {
                "prop_error_growth": 0.01176,
                "rollout_rel_l2_disp": 0.01637,
                "rollout_rel_l2_aux": 0.1982,
                "rollout_pos_rmse_mm": 0.2344,
                "rollout_vm_rmse_mpa": 35.23,
                "qoi_final_length_mae_mm": 1.810,
                "qoi_mushroom_width_mae_mm": 3.148,
                "qoi_peak_vm_mae_mpa": 2.297,
                "qoi_t_peak_vm_mae_ms": 0.01064,
            },
            # ADR-0076: the gradient family (metrics-gradient.json's `metrics`
            # block, the scored sets). A quantity with no judged value carries
            # its counts only.
            "gradient": {
                "gradient_rel_l2_final_length": 0.3001,
                "gradient_sign_final_length": 1.0,
                "gradient_floor_final_length": 0.02975,
                "gradient_n_judged_final_length": 9.0,
                "gradient_n_reported_final_length": 0.0,
                "gradient_rel_l2_mushroom_width": 0.4694,
                "gradient_sign_mushroom_width": 1.0,
                "gradient_floor_mushroom_width": 0.02662,
                "gradient_n_judged_mushroom_width": 9.0,
                "gradient_n_reported_mushroom_width": 0.0,
                "gradient_n_judged_peak_von_mises": 0.0,
                "gradient_n_reported_peak_von_mises": 9.0,
                "gradient_n_judged_t_peak_von_mises": 0.0,
                "gradient_n_reported_t_peak_von_mises": 9.0,
            },
        },
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.01176},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.00928},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.00811},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.01053},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.008683},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.007935},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.01855},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.01424},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.01631},
        },
        notes=(
            "Native time-conditioned Transolver (ADR-0054): each frame is "
            "predicted independently from the reference geometry + normalized "
            "query time + impact-velocity scalar, history-free with no rollout "
            "accumulation, so one-step is N/A (the faithful thuml structural "
            "scheme, not autoregressive). Seed 2 of the s1-s2 pair, val-selected "
            "model-best-100000.pt, run taylor-transolver-tc-s2. PROVISIONAL "
            "(ADR-0044/0045): a best-effort native implementation, not validated "
            "against a published Taylor-Transolver number. On Taylor it is the "
            "strongest baseline by a wide margin (~14x lower displacement "
            "relative L2 than CGN on test_interp) because avoiding rollout "
            "accumulation dominates on this smooth-kinematics task. Pooled "
            "relative L2 headline (ADR-0055) from the 2026-08-16 re-eval. "
            "Gradient family (ADR-0076), run 2026-12-27 on this checkpoint at "
            "steps of 1 and 2 m/s with the loading scalar perturbed (GPU): the "
            "sensitivities of final length and mushroom width have the right "
            "sign on all nine judged values, with relative L2 0.30 and 0.47, "
            "and the model's own floor is 0.03 on both, so its finite "
            "differences are resolved at these steps; no stress-quantity value "
            "is judged."
        ),
    ),
    BaselineResult(
        family="transolver_plus",
        label="Transolver++",
        scheme="time-conditioned",
        reference=(
            "Luo, H., Wu, H., Zhou, H., Wang, J., & Long, M. (2025). "
            "Transolver++: An Accurate Neural Solver for PDEs on Million-Scale "
            "Geometries. https://arxiv.org/abs/2502.02414. Adapted per ADR-0057 "
            "(thuml reference implementation github.com/thuml/Transolver_plus)."
        ),
        provisional=True,
        run_commit="5b84119",
        run_date="2026-08-18",
        metrics={
            "test_interp": {
                "prop_error_growth": 0.006477,
                "rollout_rel_l2_disp": 0.00936,
                "rollout_rel_l2_aux": 0.1733,
                "rollout_pos_rmse_mm": 0.1045,
                "rollout_vm_rmse_mpa": 28.28,
                "qoi_final_length_mae_mm": 0.6428,
                "qoi_mushroom_width_mae_mm": 0.3318,
                "qoi_peak_vm_mae_mpa": 2.103,
                "qoi_t_peak_vm_mae_ms": 0.00132,
            },
            "test_extrap": {
                "prop_error_growth": 0.01228,
                "rollout_rel_l2_disp": 0.01765,
                "rollout_rel_l2_aux": 0.1932,
                "rollout_pos_rmse_mm": 0.2521,
                "rollout_vm_rmse_mpa": 34.37,
                "qoi_final_length_mae_mm": 2.505,
                "qoi_mushroom_width_mae_mm": 2.612,
                "qoi_peak_vm_mae_mpa": 4.605,
                "qoi_t_peak_vm_mae_ms": 0.01132,
            },
            # ADR-0076: the gradient family (metrics-gradient.json's `metrics`
            # block, the scored sets). A quantity with no judged value carries
            # its counts only.
            "gradient": {
                "gradient_rel_l2_final_length": 0.7551,
                "gradient_sign_final_length": 0.8889,
                "gradient_floor_final_length": 0.1518,
                "gradient_n_judged_final_length": 9.0,
                "gradient_n_reported_final_length": 0.0,
                "gradient_rel_l2_mushroom_width": 0.467,
                "gradient_sign_mushroom_width": 1.0,
                "gradient_floor_mushroom_width": 0.01102,
                "gradient_n_judged_mushroom_width": 9.0,
                "gradient_n_reported_mushroom_width": 0.0,
                "gradient_n_judged_peak_von_mises": 0.0,
                "gradient_n_reported_peak_von_mises": 9.0,
                "gradient_n_judged_t_peak_von_mises": 0.0,
                "gradient_n_reported_t_peak_von_mises": 9.0,
            },
        },
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.01183},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.009277},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.007954},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.01057},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.008565},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.007967},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.01778},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.01585},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.01931},
        },
        notes=(
            "Transolver++ (ADR-0057): the native time-conditioned Transolver "
            "with both eidetic-state knobs ON - per-point adaptive slice "
            "temperature + train-only Gumbel Rep-Slice reparameterisation. Seed "
            "2 of the s1-s2 pair (val-selected model-best-098000.pt, run "
            "taylor-transolver-tcpp-s2), seed-matched to the plain Transolver "
            "entry above (also seed 2). PROVISIONAL method comparison (ADR-0046), "
            "not a blessed baseline. It is neutral-to-worse than plain "
            "Transolver here: test_interp displacement is a statistical tie "
            "(0.00936 vs 0.00938) with von Mises ~1% lower, but test_extrap "
            "displacement is ~8% worse (0.01765 vs 0.01637). The extrap gain "
            "seen on seed 1 flips sign on seed 2, so there is no robust "
            "out-of-distribution win. Consistent with Transolver++ being "
            "designed for million-scale geometries: its eidetic-state edits do "
            "not help these O(10^4)-particle impact meshes, which are "
            "near-saturated for operator-architecture tweaks. Pooled relative "
            "L2 headline (ADR-0055). Gradient family (ADR-0076), run 2026-12-27 "
            "on this checkpoint at steps of 1 and 2 m/s with the loading scalar "
            "perturbed (GPU): the sensitivity of mushroom width has the right "
            "sign on all nine judged values (relative L2 0.47, floor 0.01); "
            "that of final length on eight of nine, with relative L2 0.76 and "
            "a floor of 0.15, so its two step sizes disagree more than the "
            "plain Transolver's; no stress-quantity value is judged."
        ),
    ),
    BaselineResult(
        family="geoflare",
        label="GeoFLARE",
        scheme="autoregressive",
        reference=(
            "Adams, R., et al. (NVIDIA). GeoTransolver. arXiv:2512.20399; with "
            "Puri, R., et al. FLARE: Fast Low-rank Attention Routing Engine. "
            "arXiv:2508.12594. GeoFLARE is GeoTransolver with the FLARE attention "
            "backend (attention_type GALE_FA; ADR-0045)."
        ),
        provisional=True,
        run_commit="6d65193",
        run_date="2026-08-13",
        metrics={
            "test_interp": {
                "prop_closure_ratio": 126.0,
                "prop_error_growth": 0.01722,
                "rollout_rel_l2_disp": 0.04014,
                "rollout_rel_l2_aux": 0.2202,
                "rollout_pos_rmse_mm": 0.4086,
                "rollout_vm_rmse_mpa": 34.90,
                "one_step_pos_rmse_mm": 0.003229,
                "one_step_vm_rmse_mpa": 27.44,
                "qoi_final_length_mae_mm": 0.9388,
                "qoi_mushroom_width_mae_mm": 2.377,
                "qoi_peak_vm_mae_mpa": 1.407,
                "qoi_t_peak_vm_mae_ms": 0.007645,
            },
            "test_extrap": {
                "prop_closure_ratio": 43.26,
                "prop_error_growth": 0.01621,
                "rollout_rel_l2_disp": 0.01461,
                "rollout_rel_l2_aux": 0.1939,
                "rollout_pos_rmse_mm": 0.2106,
                "rollout_vm_rmse_mpa": 34.82,
                "one_step_pos_rmse_mm": 0.004869,
                "one_step_vm_rmse_mpa": 32.84,
                "qoi_final_length_mae_mm": 0.3326,
                "qoi_mushroom_width_mae_mm": 1.966,
                "qoi_peak_vm_mae_mpa": 3.439,
                "qoi_t_peak_vm_mae_ms": 0.001331,
            },
        },
        case_metrics={
            "T-20-60-130": {"rollout_rel_l2_disp": 0.07058},
            "T-20-80-130": {"rollout_rel_l2_disp": 0.02581},
            "T-20-100-130": {"rollout_rel_l2_disp": 0.02668},
            "T-20-60-170": {"rollout_rel_l2_disp": 0.02403},
            "T-20-80-170": {"rollout_rel_l2_disp": 0.03622},
            "T-20-100-170": {"rollout_rel_l2_disp": 0.05754},
            "T-20-60-200": {"rollout_rel_l2_disp": 0.01445},
            "T-20-80-200": {"rollout_rel_l2_disp": 0.01576},
            "T-20-100-200": {"rollout_rel_l2_disp": 0.01364},
        },
        notes=(
            "Native autoregressive GeoFLARE under the ADR-0049 repaired recipe "
            "(velocity history + working-frame noise): run "
            "taylor-geoflare-n02-vh-adr0049, 100k steps - budget-matched to "
            "the time-conditioned Transolver row - val-selected "
            "model-best-090000.pt, single seed. Selected as the AR "
            "representative on val displacement relative L2 (0.0146, vs "
            "0.0179 rad2x / 0.0201 vh-250k / 0.0351 n02 / 0.0773 pre-repair "
            "ADR-0047; rescored 2026-08-28). Standing: behind the Transolver "
            "rows in-distribution (test_interp displacement relative L2 "
            "0.0401 vs 0.0213 AR / 0.0094 TC) - but it posts the BEST "
            "test_extrap displacement on the table (0.0146 vs 0.0164 "
            "Transolver-TC, 0.0418 Transolver-AR, 0.5547 CGN) and the best "
            "extrap final-length (0.33 mm), uniformly across all three "
            "200 m/s cases (0.0137/0.0144/0.0157, no outlier) - this run is "
            "genuinely better at the velocity extrapolation than at part of "
            "the interpolation split, an OOD-robustness note for the "
            "geometry cross-attention. The AR extremes edge replicates: "
            "peak-vm 1.41 MPa beats both TC rows (2.16/2.10) though not "
            "Transolver-AR (1.11). PROVISIONAL (ADR-0045/0046), single "
            "seed; no time-conditioned GeoFLARE run exists on Taylor yet. "
            "Relative-L2/QoI values recomputed 2026-08-28 from the run's "
            "saved rollouts under the exact evaluator recipe (see module "
            "header); pooled relative L2 headline (ADR-0055)."
        ),
    ),
)


def _impact_velocity(case_id: str) -> float:
    """Impact speed (m/s) from a Taylor case id ``T-20-<geom>-<velocity>``."""
    return float(case_id.rsplit("-", 1)[1])


def _bar_length_line(case_id: str) -> str:
    """The sweep line a case lies on: its bar length, ``"L60"`` etc."""
    return f"L{case_id.split('-')[2]}"


def _free_flight_at(
    trajectory: CaseTrajectory, v_from: float, v_to: float, seed_frames: int
) -> CaseTrajectory:
    """Taylor's perturbed seed: the stored lattice in free flight at ``v_to``.

    Verified on every benchmark case (2026-11-08, design note of ADR-0076):
    frames 0–5 are exact free flight, zero stress, and the bar is still
    0.26 mm short of the wall at frame 5 even at 200 m/s, so a perturbed
    seed stays contact-free for any ``|v_to − v_from|`` up to ~25 m/s.
    """
    return free_flight_seed(
        trajectory,
        velocity_from=v_from,
        velocity_to=v_to,
        seed_frames=seed_frames,
        kinematic_types=(WALL_NODE_TYPE,),
    )


#: ADR-0076, first instance: sensitivities to the impact velocity along each
#: bar-length line, the four ADR-0019 quantities. The noise terms are declared
#: assumptions, revisited when the convergence case is measured (README
#: Roadmap); each `basis` says where its number comes from.
GRADIENT_FAMILY = GradientFamily(
    parameter="impact_velocity_m_s",
    parameter_of=_impact_velocity,
    line_of=_bar_length_line,
    noise={
        "final_length": QoiNoise(
            absolute=0.5,
            basis="an extent read from particle centres is uncertain by about "
            "one SPH lattice spacing, 0.5 mm at the benchmark resolution",
        ),
        "mushroom_width": QoiNoise(
            absolute=0.5,
            basis="as final_length: one lattice spacing, 0.5 mm",
        ),
        "peak_von_mises": QoiNoise(
            relative=0.01,
            basis="the card declares a particle-scale floor of ~0.12 relative L2 "
            "on the von Mises field; the particle mean averages that jitter "
            "down, and 1 % of the peak is declared as a conservative stand-in "
            "until the convergence case is measured",
        ),
        "t_peak_von_mises": QoiNoise(
            absolute=0.002,
            basis="the time of a peak is read at the 2 µs output interval; one "
            "interval is the least it can be wrong by",
        ),
    },
    deltas=(1.0, 2.0),
    perturb_seed=_free_flight_at,
    parameter_is_loading_scalar=True,
)


SPEC = BenchmarkSpec(
    card=CARD,
    results=RESULTS,
    splits={
        "train": tuple(TRAIN),
        "val": tuple(VAL),
        "test_interp": tuple(TEST_INTERP),
        "test_extrap": tuple(TEST_EXTRAP),
    },
    eval_splits=("val", "test_interp", "test_extrap"),
    aux_field=AUX_FIELD,
    qois=dict(QOIS),
    boundary_feature_fn=wall_distance_feature,
    dataset_id="2D-Copper-Bar-Taylor-Impact",
    case_parameters=case_parameters,
    kinematic_types=(WALL_NODE_TYPE,),
    mesh_transform=native_mesh_transform,
    scripted_types=(WALL_NODE_TYPE,),
    # ADR-0064: *MAT_ELASTIC_PLASTIC_HYDRO hardening curve, deck-verbatim
    # knots (incl. the non-monotone 251.1 -> 250.9 pair), MPa working units.
    hardening_curve=(
        (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            10.0,
            15.0,
            20.0,
        ),
        (
            199.3,
            251.1,
            250.9,
            321.4,
            344.8,
            362.8,
            376.6,
            387.7,
            395.4,
            406.4,
            415.9,
            416.7,
            419.0,
            421.1,
            422.2,
            422.2,
        ),
    ),
    loading_scalar=_impact_velocity,
    gradient_family=GRADIENT_FAMILY,
)

__all__ = [
    "TRAIN",
    "VAL",
    "TEST_INTERP",
    "TEST_EXTRAP",
    "HELD_ASIDE",
    "ALL_BENCHMARK_CASES",
    "AUX_FIELD",
    "QOIS",
    "WALL_NODE_SPACING_MM",
    "WALL_NODE_TYPE",
    "WALL_SPAN_MM",
    "WALL_X_MM",
    "native_mesh_transform",
    "wall_distance_feature",
    "CARD",
    "SPEC",
]
