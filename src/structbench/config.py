"""Grouped run configuration: typed sections, strict loading (ADR-0032, ADR-0035).

A run config is a TOML file with sections mirroring ownership::

    [run]       benchmark, seed                     (orchestration)
    [model]     family + every field of the family  (architecture)
    [train]     every schedule field                (optimization)

Loading is strict: unknown sections or keys are errors, and ``[model]`` /
``[train]`` must be complete — a missing key is an error, never a silent
fallback to a dataclass default. The dataclass defaults below exist only for
programmatic construction (tests, notebooks); TOML-driven runs state every
value explicitly. The one exception is ``[train].lr_decay_steps``, which is
*derived* from ``training_steps`` to hold the reference LR-anneal depth and
must not be set in the file (see :func:`_derive_lr_decay_steps`).

Benchmark *protocol* (``input_frames``, horizon, eval times) is not free run
configuration: it lives on the benchmark card, pinned per benchmark ADR. Under
ADR-0035 the model's ``input_frames`` (history length) *is* the rollout seed
count, so a config whose ``[model].input_frames`` disagrees with the benchmark
card is rejected at load — the model observes exactly the frames it inputs, and
the constant-velocity backfill of ADR-0032 §4 is gone.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class CGNConfig:
    """Architecture and noise hyperparameters of the learned simulator.

    Attributes
    ----------
    input_frames : int
        Number of consecutive position frames the model takes as input per
        sample (history length); the network sees ``input_frames - 1``
        finite-difference velocities (``C`` in Sanchez-Gonzalez et al. 2023,
        so ``input_frames = C + 1``; the default 6 gives the reference C = 5).
        Under ADR-0035 this is also the rollout seed count: a rollout observes
        exactly ``input_frames`` ground-truth frames and scores
        ``[input_frames, end]`` — there is no backfill, so it must equal the
        benchmark card's ``input_frames`` (enforced at config load).
    connectivity_radius : float
        Graph connectivity radius in the mm working frame.
    hidden_dim : int
        Latent/MLP hidden width.
    message_passing_steps : int
        Number of interaction-network message-passing steps.
    nmlp_layers : int
        Number of hidden layers in each MLP.
    particle_type_embedding_size : int
        Embedding width for the particle-type lookup (used only when more than
        one particle type is present).
    noise_std : float
        Standard deviation of the random-walk training noise at the last step.
    dim : int
        Spatial dimensionality (2 for the Taylor 2D benchmark).
    max_neighbors : int
        Per-node neighbour cap for the radius graph. Size it above the true
        maximum degree at ``connectivity_radius`` so it never binds on
        physical configurations (ADR-0028).
    aux_transform : str or sequence of str
        Target-space transform for the auxiliary channels: ``"none"`` (raw
        values, the reference behaviour) or ``"asinh"``
        (``asinh(aux / aux_transform_scale)``). A heavy-tailed auxiliary field
        (notch-impact max principal strain: bulk ~1e-3, tail ~1) z-scores its
        decision region into the distribution bulk where MSE under-resolves
        it; the transform spreads that region before normalization. Stats,
        the training target, and the decoder all live in transformed space;
        predictions are inverted back to raw units inside the simulator, so
        the evaluation contract is unchanged. A scalar applies to every aux
        channel; a per-channel list must match the run's channel count
        (ADR-0059).
    aux_transform_scale : float or sequence of float
        Scale ``s`` of the transform's linear-to-log knee (scalar or
        per-channel, like ``aux_transform``). For a thresholded crack field,
        the QoI threshold (0.01 strain) is the natural knee.
    """

    input_frames: int = 6
    connectivity_radius: float = 1.5
    hidden_dim: int = 64
    message_passing_steps: int = 5
    nmlp_layers: int = 1
    particle_type_embedding_size: int = 9
    noise_std: float = 0.02
    dim: int = 2
    max_neighbors: int = 32  # project-wide backstop cap (M-B, 2026-07-06)
    aux_transform: str | tuple[str, ...] = "none"
    aux_transform_scale: float | tuple[float, ...] = 0.01


@dataclass
class MGNConfig:
    """MGN family hyperparameters (ADR-0043 §8; ADR-0041 v0.3).

    Attributes
    ----------
    input_frames : int
        The benchmark's **seed / scored-span protocol** (ADR-0035): the rollout
        observes this many ground-truth frames and scores ``[input_frames,
        end]``, so it must equal the benchmark card's ``input_frames`` (enforced
        at config load) and is shared across families for a common scored span.
        It is NOT the model's history length — that is decoupled into
        ``history_frames`` (ADR-0053). The deforming_plate protocol pins 2.
    dim : int
        Spatial dimensionality (3 for the deforming_plate benchmark).
    hidden_dim : int
        Latent/MLP hidden width.
    message_passing_steps : int
        Number of interaction-network message-passing steps.
    nmlp_layers : int
        Number of hidden layers in each MLP.
    node_type_size : int
        Embedding width for the node-type one-hot lookup.
    world_edge_radius : float
        World-space (radius-graph) connectivity radius in the mm working
        frame; measured-SI confirmed (0.03 m × 1e3, ADR-0042 §2b note).
    noise_std : float
        Standard deviation of the random-walk training noise at the last
        step.
    normalizer_warmup_steps : int
        Number of training steps over which the online feature/target
        normalizers accumulate statistics before their outputs are used.
    history_frames : int
        The model's **history length** (ADR-0053, decoupling model history from
        the ``input_frames`` seed protocol): how many trailing finite-difference
        velocities from the seed window enter the node features. ``0`` (the
        reference recipe) is Markovian in position; ``k`` appends the last ``k``
        velocities, bounded by ``input_frames - 1``. Any ``k > 0`` gives the
        family momentum awareness, switches the training noise from single-frame
        Gaussian to the CGN random-walk over the window (so the velocity
        features are consistently noisy), and adopts the GNS adjusted-next
        target: the model de-noises the velocity, not the accumulated position
        offset. Supersedes the ADR-0049 ``velocity_history`` boolean
        (``False`` → ``0``, ``True`` → ``input_frames - 1``).
    mesh_edge_max_stretch : float
        Drop mesh-edge messages whose current length exceeds this multiple
        of their rest length, in training and rollout alike (ADR-0049).
        Dropped (torn) pairs regain world-edge eligibility. ``0.0`` (the
        reference behaviour) disables the gate. Motivated by the Taylor
        failure diagnosis: the synthesized SPH lattice stretches up to 31x
        its rest length in the mushroom foot, poisoning message passing.
    """

    input_frames: int = 2
    dim: int = 3
    hidden_dim: int = 128
    message_passing_steps: int = 15
    nmlp_layers: int = 2
    node_type_size: int = 9
    world_edge_radius: float = 30.0  # working frame (mm); measured (ADR-0042 §2b)
    noise_std: float = 0.003
    normalizer_warmup_steps: int = 1000
    history_frames: int = 0
    mesh_edge_max_stretch: float = 0.0


@dataclass
class TransolverConfig:
    """Native Transolver family (ADR-0041 step ②; recipe pins in ADR-0044).

    ``weight_decay``/``max_grad_norm`` are family-recipe knobs and live here
    rather than on TrainConfig (precedent: ``MGNConfig.noise_std``), keeping
    the strict ``[train]`` schema family-uniform.

    Attributes
    ----------
    input_frames : int
        The benchmark's **seed / scored-span protocol** (ADR-0035): the rollout
        observes this many ground-truth frames and scores ``[input_frames,
        end]``, so it must equal the benchmark card's ``input_frames`` (enforced
        at config load) and is shared across families for a common scored span.
        It is NOT the model's history length — that is decoupled into
        ``history_frames`` (ADR-0053). The deforming_plate protocol pins 2.
    dim : int
        Spatial dimensionality (3 for the deforming_plate benchmark).
    hidden_dim : int
        Latent channel width ``C`` of the Transolver blocks. Reference value
        is the Transolver paper's irregular-mesh Elasticity configuration
        (Wu et al., ICML 2024; ADR-0044 records the recipe) — same source
        for ``n_layers``/``n_heads``/``slice_num``/``mlp_ratio``/``dropout``
        below.
    n_layers : int
        Number of stacked Transolver blocks ``L``.
    n_heads : int
        Number of physics-attention heads ``H`` per block.
    slice_num : int
        Number of physics-attention slice tokens ``M`` the mesh is projected
        onto before attention.
    mlp_ratio : int
        Feed-forward expansion ratio inside each block (hidden width =
        ``mlp_ratio * hidden_dim``).
    dropout : float
        Dropout probability applied within each Transolver block.
    node_type_size : int
        Embedding width for the node-type one-hot lookup (MGN parity).
    noise_std : float
        Standard deviation of the random-walk training noise at the last
        step, applied to NORMAL-typed nodes only (ADR-0043 §4, MGN parity).
        Active only at ``frames_per_call == 1``: injected single-step noise is
        a k=1 robustness mechanism, replaced at ``k>1`` by the pushforward
        (1<k<T) or dropped (one-shot). A nonzero value is INERT at ``k>1`` and
        the trainer logs a warning (ADR-0050/0051).
    normalizer_warmup_steps : int
        Number of training steps over which the online feature/target
        normalizers accumulate statistics before their outputs are used
        (MGN parity).
    weight_decay : float
        AdamW weight decay of the method-native optimizer recipe (thuml
        reference value 1e-5).
    max_grad_norm : float
        Global-norm gradient clip of the method-native optimizer recipe
        (thuml reference value 0.1; ``0`` disables the clip).
    history_frames : int
        The model's **history length** (ADR-0053, decoupling model history from
        the ``input_frames`` seed protocol): how many trailing finite-difference
        velocities from the seed window enter the node features. ``0`` (the
        reference recipe) is Markovian in position; ``k`` appends the last ``k``
        velocities, bounded by ``input_frames - 1``. Any ``k > 0`` gives the
        family momentum awareness, switches the training noise from single-frame
        Gaussian to the CGN random-walk over the window (so the velocity
        features are consistently noisy), and adopts the GNS adjusted-next
        target: the model de-noises the velocity, not the accumulated position
        offset. Supersedes the ADR-0049 ``velocity_history`` boolean
        (``False`` → ``0``, ``True`` → ``input_frames - 1``).
    frames_per_call : int
        Prediction-scheme axis (ADR-0050/0051): number of frames the decoder
        emits per forward call. ``1`` (default) is today's autoregressive
        next-step scheme — byte-identical to the pre-0051 recipe — and is also
        the legacy-checkpoint fallback (a ``config.json`` written before this
        field reconstructs as ``frames_per_call=1``, so old Transolver
        checkpoints load unchanged). ``0`` is the one-shot sentinel: it
        resolves at train time to ``T_working - input_frames`` (the scored
        horizon of the loaded, ``train_frames``-truncated trajectories) and the
        *resolved* integer is written back into ``config.json`` so evaluation
        rebuilds the identical decoder head without re-resolving. ``1 < k < T``
        is temporal bundling (MP-PDE). The decoder head width is
        ``frames_per_call * (dim + 1)``, so a checkpoint's ``k`` is fixed at
        train time; k>1 is a Transolver-only scheme (the neural-CFL audit in
        ADR-0051 keeps message-passing backbones at k=1).
    impact_velocity_feature : bool
        Append the case's scalar loading parameter (impact velocity, resolved
        per case via the benchmark spec's ``loading_scalar``) as a single
        global node-feature channel broadcast to every node; a benchmark
        that names several ``case_scalars`` gives one channel each, and the
        run record lists the names. ``False``
        (default) is byte-identical to the pre-existing recipe. This is the
        operator-learning / one-shot convention established by the official
        Transolver / GeoTransolver / CrashSolver publications — a *known scalar
        loading parameter*, distinct from ``history_frames`` (which is the
        autoregressive GNS/MeshGraphNets per-node velocity window). It matters
        for the one-shot (``frames_per_call=0``) baseline, which is otherwise
        velocity-blind: with ``history_frames=0`` the model sees only the
        single most-recent frame, so it cannot infer the impact speed without
        this scalar. A per-node initial-velocity *field* (rather than a global
        scalar) is the natural refinement for spatially-structured loading.
    time_conditioned : bool
        Use the faithful thuml time-conditioned (``Time_Input``) prediction
        scheme (ADR-0054): the model maps ``(static geometry, node types,
        scalar impact velocity?, prescribed boundary state at t, query time t)
        -> absolute state at t``, history-free and non-autoregressive. This is
        Transolver's *native structural* scheme (the Plasticity template), as
        opposed to the fluid (Navier-Stokes) autoregressive + velocity-history
        convention. ``False`` (default) is byte-identical to the pre-0053
        recipe. Mutually exclusive with a nonzero ``history_frames`` window and
        the ``k>1`` bundling axis: requires ``history_frames=0`` and
        ``frames_per_call=1`` (enforced at config load and simulator
        construction); composes with ``impact_velocity_feature``.
    adaptive_temperature : bool
        Transolver++ eidetic-state edit #1 (ADR-0057): replace the single
        learned per-head temperature scalar with a per-point, per-head
        temperature from a small MLP of the head embedding plus a learned
        per-head bias, clamped positive. Counters the slice-weight collapse to
        average pooling measured on Taylor/notch (``scratch`` KL diagnostic).
        ``False`` (default) is byte-identical to the pre-0057 recipe.
    slice_reparam : bool
        Transolver++ eidetic-state edit #2 (ADR-0057): add Gumbel(0,1) noise to
        the slice logits before the softmax (differentiable categorical
        sampling), sharpening slice assignment. TRAIN-ONLY here (ADR-0057
        decision D2): inference stays deterministic — a declared deviation from
        upstream, which samples at eval too. ``False`` (default) is
        byte-identical to the pre-0057 recipe. Independent of
        ``adaptive_temperature`` (each edit is separately ablatable).
    aux_input : bool
        ADR-0060 state-feedback surface: consume the run's aux channel block
        (ADR-0059 selection) at the LAST input frame as node features —
        teacher-forced in training, oracle-or-self-fed in rollout (the
        evaluator reports both). Autoregressive-only: rejected at load with
        ``time_conditioned=true`` (no evolving state to consume) or
        ``frames_per_call != 1`` (state feedback through bundles is out of
        scope). No noise is injected on state inputs (ADR-0060: measure
        accumulation before engineering against it). ``False`` (default) is
        byte-identical.
    aux_input_noise_std : float or sequence of float
        ADR-0061 stability knob 1: Gaussian noise on the teacher-forced
        state input during training, scaled PER CHANNEL by the batch's
        per-channel standard deviation of ``input_aux`` (an absolute scale
        is meaningless across the mixed-unit state channels). Scalar =
        same relative scale for every channel; per-channel list refines it.
        The target stays the clean GT state, so the model learns to
        contract perturbed states. Requires ``aux_input = true``. ``0.0``
        (default) is byte-identical.
    aux_input_pushforward : bool
        ADR-0061 stability knob 2: detached two-step training chains on the
        STATE channel only — step B consumes step A's predicted state
        (no gradient through A) while positions stay teacher-forced; the
        loss is the mean of both steps. Trains contraction of the model's
        own one-step state error distribution (~2x step cost; samples use
        two consecutive targets). Requires ``aux_input = true``. ``False``
        (default) is byte-identical.
    flow_map : bool
        ADR-0062 anchored flow map: a mode OF the time-conditioned scheme
        that conditions each query on a movable anchor (complete state +
        kinematics at frame ``t0``) and the offset ``Δt`` instead of
        absolute time, trained on uniformly sampled ``(t0, Δt)`` pairs and
        evaluated by re-anchoring every ``m`` frames (self- and
        oracle-anchored modes). Requires ``time_conditioned = true`` and
        ``aux_input = true`` (the ADR-0060 aux_input+TC rejection is
        narrowed to accept exactly this combination); incompatible with
        ``aux_input_pushforward``. ``False`` (default) is byte-identical.
    flow_map_anchor_time : bool
        ADR-0062: feed the anchor's normalized time ``t0/(time_ref-1)`` as a
        broadcast scalar node feature. ``False`` (with
        ``impact_velocity_feature = false``) is the Markov ablation — the
        model conditions on ``(anchor state, Δt, static geometry)`` alone.
        Inert (any value accepted, ignored) when ``flow_map = false``.
    flow_map_max_dt : int
        ADR-0062: cap on the training offset ``Δt`` (``t <= t0 + max_dt``);
        ``0`` (default) = no cap (offsets up to the horizon). Non-default
        requires ``flow_map = true``.
    flow_map_eval_intervals : sequence of int
        ADR-0062: the re-anchoring intervals ``m`` evaluated per run, each
        in self-anchored and oracle-anchored modes (recorded under
        ``rollout_m{m}_*`` / ``rollout_oracle_m{m}_*`` keys). Required
        non-empty when ``flow_map = true`` (positive, strictly increasing);
        must be empty otherwise.
    flow_map_canonical_interval : int
        ADR-0062: the interval whose SELF-ANCHORED rollout additionally
        writes the standard ``rollout_*`` keys, artifacts, and QoIs (so
        cross-run tooling reads flow-map runs unchanged). ``0`` (default) =
        the first (smallest) listed interval; otherwise must be a member of
        ``flow_map_eval_intervals``. Non-default requires ``flow_map = true``.
    flow_map_pushforward : bool
        ADR-0063 contraction knob 1: two-hop anchor chains. Each sample is
        a triple ``(t0, t1, t2)``; step A teacher-forces the GT anchor at
        ``t0`` and predicts the state at ``t1-1`` and ``t1`` (the pair a
        re-anchor consumes), the anchor at ``t1`` is rebuilt from those
        predictions DETACHED (house kinematic clamps), and step B predicts
        ``t2`` from it. Loss = mean of the three query losses (2:1
        clean:dirty); normalizers accumulate on the clean queries only.
        Trains contraction of the model's own joint anchor error. ~3x
        forward cost. Requires ``flow_map = true``. ``False`` (default) is
        byte-identical.
    flow_map_anchor_noise_pos : float
        ADR-0063 contraction knob 2a: COMMON-MODE Gaussian noise on the
        anchor position pair at train time — one draw per node added to
        BOTH pair frames, corrupting the anchor displacement while
        cancelling exactly in the FD velocity. Absolute working units (mm).
        The component structure is measurement-dictated (anchor-pair error
        correlation 0.991; independent per-frame noise mis-rehearses the
        interface ~30x). Kinematic rows stay clean; targets stay clean GT.
        Requires ``flow_map = true``. ``0.0`` (default) is byte-identical.
    flow_map_anchor_noise_vel : float
        ADR-0063 contraction knob 2b: DIFFERENTIAL Gaussian noise on the
        anchor pair — a draw added to the ``t0-1`` frame only, corrupting
        the FD velocity by its std while leaving the anchor position
        untouched. Absolute working units (mm per frame). Requires
        ``flow_map = true``. ``0.0`` (default) is byte-identical.
    flow_map_structured_heads : bool
        ADR-0064: constitutively-structured admissible state heads (the
        return-map decoder). The state slice is reinterpreted: peeq =
        fed-anchor-peeq + softplus(raw) (never below its anchor — hand-off
        level D3 = 0 by construction) and deviator = sigma_y(peeq) * v *
        tanh(|v|_vm)/|v|_vm (composed von Mises <= sigma_y by construction,
        D2 = 0); internal energy/density unconstrained. Requires
        ``flow_map = true``, the benchmark's ``hardening_curve``, and the
        canonical 6-channel state block (validated at load). Mutually
        exclusive with ``flow_map_consistency_hinge``. ``False`` (default)
        is byte-identical.
    flow_map_consistency_hinge : float
        ADR-0064 comparator: soft admissibility penalties on the
        unstructured head, weight lambda on relu(vm_comp - sigma_y(peeq))/
        sigma_y0 + relu(peeq_anchor - peeq)/peeq_scale. Requires
        ``flow_map = true``; ``0.0`` (default) is byte-identical; >= 0;
        mutually exclusive with ``flow_map_structured_heads``.
    two_site_decoder : str
        ADR-0075 clause 3: how the anchored flow map carries the element-site
        state of a benchmark that declares ``state_site = "element"``.
        ``"off"`` (default, byte-identical) predicts the nodal view only, as
        every pre-0075 run does. ``"return_map"`` is the admissible arm: the
        network predicts nodal kinematics and the simulator derives the
        element state by the material class's radial return from the carried
        anchor state, the strain increment of each element and the case's
        own law (``spec.constitutive_law``), so yield admissibility,
        plastic-strain monotonicity and a traceless deviator hold by
        construction. ``"corner_mean"`` is the unconstrained two-site arm:
        the element state is the mean of the corner nodes' predicted state
        channels. The direct return map did not train on a metal (plan 3a
        note 2026-11-08: stress derived from predicted kinematics amplifies
        displacement error by ``E / std sigma``), so the admissible arm is
        tested in two further forms that read no predicted kinematics
        (ADR-0075 clause 3 note, 2026-11-08): ``"admissible_coords"`` reads
        the corner mean of the network's state slice as coordinates in which
        every point is admissible (plastic strain = the carried anchor value
        + softplus; the deviator a trace-free direction times a radius in
        ``[0, 1)`` times the yield stress of the case's law at the updated
        plastic strain; the mean stress a free channel), with no
        constitutive call; ``"projected_trial"`` reads it as an
        unconstrained trial state that the radial return projects onto the
        admissible set inside the training graph (closed form, non-expansive
        in the law's metric). All four score the element state against the
        stored one and report the projected nodal view beside it. Requires
        ``flow_map = true``, a benchmark with an element site, and
        ``train.aux_fields`` equal to the benchmark's ``state_channels`` (the
        nodal view is the projection of exactly the state block); the three
        law-reading decoders (``return_map``, ``admissible_coords``,
        ``projected_trial``) also require the benchmark's
        ``constitutive_law`` and the canonical layout
        ``("stress_axisymmetric", "effective_plastic_strain")``.
        Incompatible with ``flow_map_structured_heads`` and
        ``flow_map_consistency_hinge`` (3a scope). ``flow_map_pushforward``
        (the two-hop chain, one generation) is accepted for
        ``corner_mean``, ``admissible_coords`` and ``projected_trial``:
        the element state is carried across the mid-chain anchor (ADR-0075
        note 2026-11-11); ``return_map`` has no chain.
    flow_map_pushforward_generations : int
        ADR-0063 amendment (2026-09-10): GraphCast-style GENERATION
        curriculum on the pushforward chain. ``G > 1`` deepens the chain to
        up to ``G`` successive detached re-anchor events (each generation's
        anchor built from the previous generation's predicted pair, house
        clamps throughout), annealed in equal phases over training
        (``g(step) = min(G, 1 + floor(step * G / training_steps))``) so the
        model meets its own 2nd..Gth-generation anchor-error distribution
        only after learning the earlier ones. ``1`` (default) is the plain
        ADR-0063 two-hop chain, byte-identical. Requires
        ``flow_map_pushforward = true`` when ``> 1``. Forward cost of phase
        ``g`` is ``2g + 1`` queries per step.
    """

    input_frames: int = 2
    dim: int = 3
    hidden_dim: int = 128
    n_layers: int = 8
    n_heads: int = 8
    slice_num: int = 64
    mlp_ratio: int = 1
    dropout: float = 0.0
    node_type_size: int = 9
    noise_std: float = 0.003
    normalizer_warmup_steps: int = 1000
    weight_decay: float = 1e-5
    max_grad_norm: float = 0.1
    history_frames: int = 0
    frames_per_call: int = 1
    impact_velocity_feature: bool = False
    time_conditioned: bool = False
    adaptive_temperature: bool = False
    slice_reparam: bool = False
    aux_input: bool = False
    aux_input_noise_std: float | tuple[float, ...] = 0.0
    aux_input_pushforward: bool = False
    flow_map: bool = False
    flow_map_anchor_time: bool = True
    flow_map_max_dt: int = 0
    flow_map_eval_intervals: tuple[int, ...] = ()
    flow_map_canonical_interval: int = 0
    flow_map_pushforward: bool = False
    flow_map_anchor_noise_pos: float = 0.0
    flow_map_anchor_noise_vel: float = 0.0
    flow_map_pushforward_generations: int = 1
    flow_map_structured_heads: bool = False
    flow_map_consistency_hinge: float = 0.0
    two_site_decoder: str = "off"


@dataclass
class GeoFlareConfig:
    """Native GeoFLARE family (ADR-0041 step ③; recipe pins in ADR-0045).

    "GeoFLARE" = GeoTransolver with GALE_FA attention (GALE geometry
    cross-attention + FLARE low-rank self-attention); identity and every
    upstream-faithful pin are recorded in ADR-0045. ``weight_decay``/
    ``max_grad_norm`` are family-recipe knobs on the model config
    (``MGNConfig.noise_std`` precedent; the strict ``[train]`` schema stays
    family-uniform).

    Attributes
    ----------
    input_frames : int
        The benchmark's **seed / scored-span protocol** (ADR-0035): the rollout
        observes this many ground-truth frames and scores ``[input_frames,
        end]``, so it must equal the benchmark card's ``input_frames`` (enforced
        at config load) and is shared across families for a common scored span.
        It is NOT the model's history length — that is decoupled into
        ``history_frames`` (ADR-0053). The deforming_plate protocol pins 2.
    dim : int
        Spatial dimensionality (3 for the deforming_plate benchmark).
    n_hidden : int
        Latent channel width of the GALE/GeoTransolver blocks, per the
        NVIDIA reference crash config (ADR-0045).
    n_layers : int
        Number of stacked GALE blocks. Defaults to the NVIDIA base/bumper
        reference config's value of 6 (ADR-0045); the crash config's
        override to 5 was a memory-bottleneck workaround for its ~400k-node
        meshes and is deliberately not carried over — irrelevant at
        deforming_plate's ~1.3k-node scale.
    n_heads : int
        Number of attention heads per block, shared by the GALE
        cross-attention and FLARE self-attention paths, per the NVIDIA
        reference crash config (ADR-0045).
    slice_num : int
        Dual-purpose token count, per the NVIDIA reference crash config
        (ADR-0045): the context tokenizers' slice count (the classic
        Transolver-style slice tokenization feeding the GALE
        cross-attention context) *and* the FLARE self-attention's number
        of learnable global queries — upstream wires both to the same
        constructor value, so a single field covers both roles.
    mlp_ratio : int
        Feed-forward expansion ratio inside each block (hidden width =
        ``mlp_ratio * n_hidden``), per the NVIDIA reference crash config
        (ADR-0045).
    dropout : float
        Dropout probability applied within each block.
    n_hidden_local : int
        Per-scale local-feature width produced by the ball-query
        geometric feature processor; shared by both fixed scales and
        concatenated across scales onto the input token before the first
        block.
    radius_near : float
        Ball-query radius of the near (fine) scale, in per-example
        STANDARDIZED coordinate units (ADR-0045).
    radius_far : float
        Ball-query radius of the far (coarse) scale, in per-example
        STANDARDIZED coordinate units (ADR-0045).
    neighbors_near : int
        Neighbor cap of the near-scale ball query.
    neighbors_far : int
        Neighbor cap of the far-scale ball query.
    node_type_size : int
        Embedding width for the node-type one-hot lookup (MGN/Transolver
        parity).
    noise_std : float
        Standard deviation of the random-walk training noise at the last
        step, applied to NORMAL-typed nodes only (MGN/Transolver parity).
    normalizer_warmup_steps : int
        Number of training steps over which the online feature/target
        normalizers accumulate statistics before their outputs are used
        (MGN/Transolver parity).
    weight_decay : float
        AdamW weight decay of the method-native optimizer recipe — the
        reference's AdamW-arm value from its combined Muon+AdamW
        optimizer (ADR-0045).
    max_grad_norm : float
        Global-norm gradient clip of the method-native optimizer recipe;
        ``0.0`` disables the clip, matching the reference recipe, which
        applies no clipping. The knob is kept for family-uniformity with
        ``TransolverConfig``.
    history_frames : int
        The model's **history length** (ADR-0053, decoupling model history from
        the ``input_frames`` seed protocol): how many trailing finite-difference
        velocities from the seed window enter the node features. ``0`` (the
        reference recipe) is Markovian in position; ``k`` appends the last ``k``
        velocities, bounded by ``input_frames - 1``. Any ``k > 0`` gives the
        family momentum awareness, switches the training noise from single-frame
        Gaussian to the CGN random-walk over the window (so the velocity
        features are consistently noisy), and adopts the GNS adjusted-next
        target: the model de-noises the velocity, not the accumulated position
        offset. Supersedes the ADR-0049 ``velocity_history`` boolean
        (``False`` → ``0``, ``True`` → ``input_frames - 1``).
    """

    input_frames: int = 2
    dim: int = 3
    n_hidden: int = 256
    n_layers: int = 6
    n_heads: int = 8
    slice_num: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    n_hidden_local: int = 32
    radius_near: float = 0.05
    radius_far: float = 0.25
    neighbors_near: int = 8
    neighbors_far: int = 32
    node_type_size: int = 9
    noise_std: float = 0.003
    normalizer_warmup_steps: int = 1000
    weight_decay: float = 1e-4
    max_grad_norm: float = 0.0
    history_frames: int = 0
    # ADR-0054 time-conditioning, mirrored from the Transolver family. Off
    # (default) = byte-identical autoregressive GeoFLARE. frames_per_call is
    # present so the generic TC validation (requires frames_per_call=1) applies;
    # impact_velocity_feature composes with TC for benchmarks with a loading
    # scalar (DP has none, so its TC config sets it false).
    frames_per_call: int = 1
    impact_velocity_feature: bool = False
    time_conditioned: bool = False


@dataclass
class TrainConfig:
    """Optimization schedule and loss weights for training.

    Attributes
    ----------
    benchmark : str
        Registry name resolved via :func:`structbench.benchmarks.get_benchmark`.
        Sourced from the ``[run]`` section of a grouped config.
    batch_size : int
        Number of trajectory windows per optimizer step.
    lr_init : float
        Initial Adam learning rate.
    lr_decay : float
        Multiplicative decay base for the exponential schedule.
    lr_decay_steps : int
        Step interval over which ``lr_decay`` is applied once. In TOML runs this
        is *derived* from ``training_steps`` (:func:`_derive_lr_decay_steps`), not
        read from ``[train]``; the field default is for programmatic use only.
    training_steps : int
        Total number of optimizer steps.
    val_every : int
        Validation/checkpoint interval in steps.
    w_pos : float
        Weight on the acceleration (position) loss term.
    w_aux : float
        Weight on the auxiliary loss term.
    aux_tail_weight : float or sequence of float
        Extra per-particle weight on the auxiliary loss where the (normalized,
        possibly transformed) target is above its mean:
        ``1 + aux_tail_weight * relu(z_target)``. ``0.0`` (reference) leaves
        the plain MSE. Counteracts the heavy-tail starvation of the crack
        decision region without moving the loss minimizer wholesale. A scalar
        applies to every aux channel; a per-channel list must match the run's
        channel count (ADR-0059). The relu form is only meaningful for
        non-negative channels — signed channels (e.g. deviator components)
        should declare ``0`` in the per-channel form.
    aux_fields : tuple of str, optional
        Auxiliary channel selection for this run (ADR-0059): extractor names
        whose channels concatenate in declaration order (multi-channel names
        like ``"deviatoric_stress_2d"`` contribute several). ``None``
        (default, and the key may be omitted from ``[train]``) trains on the
        benchmark's canonical declaration (``spec.aux_field``) — every
        registered benchmark's reference task. Variant fleets (the ADR-0059
        Stage-3 state blocks) set it explicitly; the resolved selection is
        recorded in the run's ``config.json``.
    train_frames : int
        Truncate every training trajectory to its first ``train_frames``
        frames before normalization statistics and windowing (the ADR-0039 §4
        recipe: train only on the scored window's frames). ``0`` (default)
        trains on full trajectories. Recipe, not protocol — the scored
        evaluation span is the benchmark spec's ``scored_frames``.
    training_span : str
        Which frames of each training trajectory the pool is drawn from
        (ADR-0078). ``"scored"`` (default): the case's scored span, frames
        below ``BenchmarkSpec.scored_frames_for(case)``, so every sample of
        every loop has all its frames, inputs and targets, inside the span
        the benchmark scores; on a benchmark that declares no span it is the
        whole stored record. ``"full"``: the whole stored record. Either way
        ``train_frames`` cuts further. Normalization statistics follow the
        pool. Recipe, not protocol.
    seed : int
        Torch RNG seed set at the start of training; fixes weight
        initialization, training-noise draws, and shuffle order. Sourced from
        the ``[run]`` section of a grouped config. Bitwise GPU reproducibility
        would additionally require deterministic kernels (scatter-add is
        nondeterministic on CUDA), which are not enabled.
    """

    benchmark: str = "taylor_impact_2d"
    batch_size: int = 32
    lr_init: float = 1e-3
    lr_decay: float = 0.1
    lr_decay_steps: int = 30000
    training_steps: int = 100000
    val_every: int = 2000
    w_pos: float = 1.0
    w_aux: float = 1.0
    aux_tail_weight: float | tuple[float, ...] = 0.0
    train_frames: int = 0
    training_span: str = "scored"
    seed: int = 0
    aux_fields: tuple[str, ...] | None = None


#: Additive floor on the exponential LR schedule applied in ``structbench.cli.train``::
#:
#:     lr(step) = lr_init * lr_decay ** (step / lr_decay_steps) + LR_SCHEDULE_FLOOR
#:
#: Single source of truth for the trainer's floor; also documents the schedule
#: whose reference anneal depth :func:`_derive_lr_decay_steps` targets.
LR_SCHEDULE_FLOOR = 1e-6

#: Reference anneal depth: the Taylor baseline runs 100k steps against
#: ``lr_decay_steps = 40000`` (2.5 periods at ``lr_decay = 0.1`` — clean decade
#: drops at 40k and 80k), ending ~1.3x the floor. :func:`_derive_lr_decay_steps`
#: holds this ``lr_decay_steps / training_steps`` ratio for every budget, so no
#: run can silently under-anneal. (Was 30000/80000 under the ADR-0028 80k
#: reference; re-pinned to the 100k default baseline, 2026-07-07.)
_REFERENCE_DECAY_STEPS_RATIO = 40000 / 100000


#: Model families dispatchable from ``[model].family`` (ADR-0032 §2).
#: ``"gns"`` is a deprecated legacy alias for the renamed CGN family
#: (ADR-0034): pre-rename run directories record ``family = "gns"`` in
#: their ``config.json`` and must stay re-evaluable. New configs say "cgn".
#: ``"mgn"`` is the native MeshGraphNets family added for deforming_plate
#: (ADR-0041). ``"transolver"`` is the native Transolver family, provisional
#: on deforming_plate alongside MGN (ADR-0041 step ②). ``"geoflare"`` is the
#: native GeoFLARE family, provisional on deforming_plate alongside MGN and
#: Transolver (ADR-0041 step ③).
MODEL_FAMILIES: dict[str, type] = {
    "cgn": CGNConfig,
    "gns": CGNConfig,
    "mgn": MGNConfig,
    "transolver": TransolverConfig,
    "geoflare": GeoFlareConfig,
}

#: ``[run]`` keys — exactly these, no more, no fewer.
_RUN_KEYS = {"benchmark", "seed"}

#: ``TrainConfig`` fields sourced from ``[run]`` rather than ``[train]``.
_RUN_SOURCED = {"benchmark", "seed"}

#: [train] keys that may be omitted from a TOML (ADR-0059).
_OPTIONAL_TRAIN_KEYS = {"aux_fields", "training_span"}

#: The values of ``TrainConfig.training_span`` (ADR-0078).
TRAINING_SPANS = ("scored", "full")

#: ``TrainConfig`` fields computed by :func:`load_run_config`, not read from the
#: ``[train]`` table (see :func:`_derive_lr_decay_steps`).
_DERIVED_TRAIN_KEYS = {"lr_decay_steps"}


@dataclass
class ResolvedRunConfig:
    """A fully-loaded grouped run config."""

    family: str
    model: Any  # instance of MODEL_FAMILIES[family]
    train: TrainConfig


class ConfigError(ValueError):
    """A run config failed strict validation; the message says how to fix it."""


#: TOML value types acceptable per annotated field type (bools are not ints).
_TYPE_OK: dict[str, tuple[type, ...]] = {
    "int": (int,),
    "float": (int, float),
    "str": (str,),
    "bool": (bool,),
}


def _check_value_types(section: str, table: dict[str, Any], cls: type) -> None:
    """Reject wrong-typed values so strict validation fails at load, not mid-run."""
    annotations = {f.name: f.type for f in fields(cls)}
    for key, value in table.items():
        expected = annotations.get(key)
        allowed = _TYPE_OK.get(str(expected))
        if allowed is None:
            continue
        if isinstance(value, bool) and expected != "bool":
            raise ConfigError(
                f"[{section}] {key} must be {expected}, got bool ({value!r})"
            )
        if not isinstance(value, allowed):
            raise ConfigError(
                f"[{section}] {key} must be {expected}, "
                f"got {type(value).__name__} ({value!r})"
            )


def _normalize_aux_knobs(cfg: Any) -> None:
    """Store per-channel aux knobs as tuples (TOML arrays arrive as lists).

    ADR-0059: ``aux_transform`` / ``aux_transform_scale`` (model) and
    ``aux_tail_weight`` / ``aux_fields`` (train) accept scalar-or-per-channel
    forms; the canonical in-config representation of the sequence form is a
    tuple so records hash/compare predictably.
    """
    knobs = (
        "aux_transform",
        "aux_transform_scale",
        "aux_tail_weight",
        "aux_fields",
        "aux_input_noise_std",
    )
    for name in knobs:
        value = getattr(cfg, name, None)
        if isinstance(value, list):
            setattr(cfg, name, tuple(value))


def _check_aux_knob_types(section: str, cfg: Any) -> None:
    """Explicit wrong-type rejection for the union-typed aux knobs (ADR-0059).

    ``_check_value_types`` keys on exact annotation strings and skips union
    annotations, so widening these knobs to scalar-or-per-channel silently
    dropped their load-time type check; this restores "strict validation
    fails at load, not mid-run" for them. A knob is a scalar of its base
    type or a non-empty tuple of them (lists were already normalized).
    """
    for name, base, label in (
        ("aux_transform", str, "str"),
        ("aux_transform_scale", (float, int), "float"),
        ("aux_tail_weight", (float, int), "float"),
        ("aux_input_noise_std", (float, int), "float"),
    ):
        if not hasattr(cfg, name):
            continue
        value = getattr(cfg, name)
        scalar_ok = isinstance(value, base) and not isinstance(value, bool)
        seq_ok = (
            isinstance(value, tuple)
            and bool(value)
            and all(isinstance(v, base) and not isinstance(v, bool) for v in value)
        )
        if not (scalar_ok or seq_ok):
            raise ConfigError(
                f"[{section}] {name} must be {label} or a list of {label}, "
                f"got {value!r}"
            )
    value = getattr(cfg, "aux_fields", None)
    if value is not None:
        if not (isinstance(value, tuple) and all(isinstance(v, str) for v in value)):
            raise ConfigError(
                f"[{section}] aux_fields must be a list of str, got {value!r}"
            )
        if len(set(value)) != len(value):
            raise ConfigError(
                f"[{section}] aux_fields entries must be unique, got {value!r}"
            )


def _require_keys(section: str, given: set[str], required: set[str]) -> None:
    missing = sorted(required - given)
    unknown = sorted(given - required)
    problems = []
    if missing:
        problems.append(f"missing keys: {', '.join(missing)}")
    if unknown:
        problems.append(f"unknown keys: {', '.join(unknown)}")
    if problems:
        raise ConfigError(f"[{section}] {'; '.join(problems)}")


def _derive_lr_decay_steps(training_steps: int) -> int:
    """Derive ``lr_decay_steps`` that holds the reference LR-anneal depth.

    The trainer decays the rate one ``lr_decay`` factor per ``lr_decay_steps``
    steps, so the end-of-run rate depends only on the ratio
    ``training_steps / lr_decay_steps`` — not on either alone. Pinning that ratio
    to the reference (100k steps / 40000 = 2.5 periods, ending ~1.3x the
    ``LR_SCHEDULE_FLOOR``) makes every step budget anneal to the same depth. That
    removes the footgun a budget override otherwise leaves open: shortening
    ``training_steps`` while ``lr_decay_steps`` stays put ends the run with the rate
    far above its floor (the 2026-07-06 CGN fleet ran 40k against an inherited
    ``lr_decay_steps = 30000`` and ended at ``lr ~ 5.6e-6``, ~4.6x its floor). A
    100k budget reproduces the reference ``40000`` exactly.
    """
    return max(1, round(training_steps * _REFERENCE_DECAY_STEPS_RATIO))


def load_run_config(path: str | Path) -> ResolvedRunConfig:
    """Load and strictly validate a grouped run config (ADR-0032).

    Parameters
    ----------
    path : str or pathlib.Path
        TOML file with ``[run]``, ``[model]`` and ``[train]`` sections.

    Returns
    -------
    ResolvedRunConfig

    Raises
    ------
    ConfigError
        On any unknown section or key, any missing required key, a flat
        (pre-0032) config, an unregistered model family, or a
        ``[model].input_frames`` that disagrees with the benchmark card
        (ADR-0035).
    """
    with open(path, "rb") as fh:
        data = tomllib.load(fh)

    arrays = sorted(k for k, v in data.items() if isinstance(v, list))
    if arrays:
        raise ConfigError(
            f"sections {', '.join(arrays)} use [[...]] (array of tables); "
            f"each must be a single table — write [{arrays[0]}], not [[{arrays[0]}]]"
        )
    flat = sorted(k for k, v in data.items() if not isinstance(v, dict))
    if flat:
        raise ConfigError(
            f"top-level keys {', '.join(flat)} — flat configs are no longer "
            "supported; use [run]/[model]/[train] sections (ADR-0032)"
        )
    sections = set(data)
    unknown_sections = sorted(sections - {"run", "model", "train"})
    if unknown_sections:
        raise ConfigError(f"unknown sections: {', '.join(unknown_sections)}")
    missing_sections = sorted({"run", "model", "train"} - sections)
    if missing_sections:
        raise ConfigError(f"missing sections: {', '.join(missing_sections)}")

    run = data["run"]
    _require_keys("run", set(run), _RUN_KEYS)
    if not isinstance(run["benchmark"], str):
        raise ConfigError(f"[run] benchmark must be str, got {run['benchmark']!r}")
    if isinstance(run["seed"], bool) or not isinstance(run["seed"], int):
        raise ConfigError(f"[run] seed must be int, got {run['seed']!r}")

    model_table = dict(data["model"])
    family = model_table.pop("family", None)
    if family is None:
        raise ConfigError("[model] missing key: family")
    if family not in MODEL_FAMILIES:
        raise ConfigError(
            f"[model] unknown family {family!r}; registered: "
            f"{', '.join(sorted(MODEL_FAMILIES))}"
        )
    model_cls = MODEL_FAMILIES[family]
    _require_keys("model", set(model_table), {f.name for f in fields(model_cls)})
    _check_value_types("model", model_table, model_cls)

    # ADR-0035: the model observes exactly the frames it inputs, so a run's
    # input_frames must equal its benchmark's protocol (no rollout backfill).
    # Enforced here when the benchmark resolves -- a registry name, or a
    # definition directory loaded by path (ADR-0032 note, 2026-11-06), which
    # the config then names by its absolute path so the run record is
    # independent of the working directory; train() re-checks against the
    # resolved spec for programmatically-built configs.
    from .benchmarks import resolve_benchmark

    bench = run["benchmark"]
    spec = resolve_benchmark(bench)
    if spec is not None and spec.source is not None:
        bench = run["benchmark"] = str(spec.source.path)
    if spec is not None:
        card_frames = spec.card.input_frames
        if model_table.get("input_frames") != card_frames:
            raise ConfigError(
                f"[model] input_frames={model_table.get('input_frames')} must equal "
                f"benchmark {bench!r} protocol input_frames={card_frames} "
                f"(a model observes exactly the frames it inputs; ADR-0035)"
            )

    train_table = dict(data["train"])
    misplaced = sorted(_RUN_SOURCED & set(train_table))
    if misplaced:
        raise ConfigError(f"[train] keys {', '.join(misplaced)} belong in [run]")
    if "lr_decay_steps" in train_table:
        raise ConfigError(
            "[train] lr_decay_steps is derived from training_steps and must not be "
            "set; remove it (config.py computes it to hold the reference anneal depth)"
        )
    train_fields = (
        {f.name for f in fields(TrainConfig)} - _RUN_SOURCED - _DERIVED_TRAIN_KEYS
    )
    # aux_fields is the one optional [train] key (ADR-0059): omitted means
    # "the benchmark's canonical aux declaration", so pre-0059 TOMLs load
    # unchanged.
    _require_keys(
        "train",
        set(train_table) - _OPTIONAL_TRAIN_KEYS,
        train_fields - _OPTIONAL_TRAIN_KEYS,
    )
    _check_value_types("train", train_table, TrainConfig)
    train_table["lr_decay_steps"] = _derive_lr_decay_steps(
        train_table["training_steps"]
    )

    train_cfg = TrainConfig(benchmark=run["benchmark"], seed=run["seed"], **train_table)
    if train_cfg.training_span not in TRAINING_SPANS:
        raise ConfigError(
            f"[train] training_span must be one of {', '.join(TRAINING_SPANS)}; "
            f"got {train_cfg.training_span!r}"
        )
    _normalize_aux_knobs(train_cfg)
    _check_aux_knob_types("train", train_cfg)

    model = model_cls(**model_table)
    _normalize_aux_knobs(model)
    _check_aux_knob_types("model", model)
    # ADR-0062: flow_map_eval_intervals is a TOML array of ints; normalize the
    # list to the canonical tuple form and reject wrong types at load (the
    # generic type check skips union/parametrized annotations).
    fm_intervals = getattr(model, "flow_map_eval_intervals", None)
    if fm_intervals is not None:
        if isinstance(fm_intervals, list):
            model.flow_map_eval_intervals = tuple(fm_intervals)
            fm_intervals = model.flow_map_eval_intervals
        if not (
            isinstance(fm_intervals, tuple)
            and all(
                isinstance(v, int) and not isinstance(v, bool) for v in fm_intervals
            )
        ):
            raise ConfigError(
                "[model] flow_map_eval_intervals must be a list of int, "
                f"got {fm_intervals!r}"
            )
    from .datasets.normalization import AUX_TRANSFORMS

    transform = getattr(model, "aux_transform", "none")
    for t in (transform,) if isinstance(transform, str) else transform:
        if t not in AUX_TRANSFORMS:
            raise ConfigError(
                f"[model] unknown aux_transform {t!r}; "
                f"supported: {', '.join(sorted(AUX_TRANSFORMS))}"
            )

    # ADR-0059: validate the aux channel selection and per-channel knob
    # lengths at load, not mid-run.
    if train_cfg.aux_fields is not None:
        from .datasets import available_aux_fields

        if not train_cfg.aux_fields:
            raise ConfigError("[train] aux_fields must name at least one field")
        bad = [n for n in train_cfg.aux_fields if n not in available_aux_fields()]
        if bad:
            raise ConfigError(
                f"[train] unknown aux_fields: {', '.join(bad)}; "
                f"available: {', '.join(sorted(available_aux_fields()))}"
            )
    if spec is not None:
        from .datasets import aux_channel_count
        from .datasets.normalization import expand_aux_knob

        names = train_cfg.aux_fields or (spec.aux_field,)
        n_channels = aux_channel_count(names)
        for section, key, value in (
            ("model", "aux_transform", getattr(model, "aux_transform", "none")),
            (
                "model",
                "aux_transform_scale",
                getattr(model, "aux_transform_scale", 0.0),
            ),
            ("train", "aux_tail_weight", train_cfg.aux_tail_weight),
            (
                "model",
                "aux_input_noise_std",
                getattr(model, "aux_input_noise_std", 0.0),
            ),
        ):
            try:
                expand_aux_knob(value, n_channels)
            except ValueError as exc:
                raise ConfigError(f"[{section}] {key}: {exc}") from None

    # Prediction-scheme axis (ADR-0050/0051): 0 is the one-shot sentinel and
    # k>=1 is the concrete frames-per-call; a negative value is a typo. Reject
    # it at load with a clear message rather than deep in simulator construction.
    frames_per_call = getattr(model, "frames_per_call", None)
    if frames_per_call is not None and frames_per_call < 0:
        raise ConfigError(
            f"[model] frames_per_call must be >= 0 (0 = one-shot k=T sentinel, "
            f"k>=1 = frames predicted per forward call); got {frames_per_call}"
        )

    # ADR-0053: the model's history length is decoupled from the input_frames
    # seed protocol. It appends the last ``history_frames`` velocities of the
    # seed window, so it is bounded by ``input_frames - 1`` (a velocity needs a
    # preceding frame) and non-negative (0 = Markovian, the reference recipe).
    history_frames = getattr(model, "history_frames", None)
    if history_frames is not None and not (
        0 <= history_frames <= model.input_frames - 1
    ):
        raise ConfigError(
            f"[model] history_frames must be in [0, input_frames-1] "
            f"(0 = Markovian; k appends the last k window velocities, ADR-0053); "
            f"got {history_frames} with input_frames={model.input_frames}"
        )

    # ADR-0054: the time-conditioned scheme is history-free and
    # non-autoregressive, so it is mutually exclusive with a nonzero history
    # window (ADR-0053) and the k-frames-per-call bundling axis. Reject the
    # combination at load rather than deep in simulator construction.
    if getattr(model, "time_conditioned", False):
        if history_frames:
            raise ConfigError(
                "[model] time_conditioned=true requires history_frames=0 "
                "(the time-conditioned scheme is history-free; ADR-0054)"
            )
        if frames_per_call != 1:
            raise ConfigError(
                "[model] time_conditioned=true requires frames_per_call=1 "
                f"(got {frames_per_call}); the time-conditioned and "
                "k-frames-per-call schemes are mutually exclusive (ADR-0054)"
            )

    # ADR-0061: the noise knob is a relative scale, so a negative entry is a
    # typo — and the train-time gate would make an all-negative knob silently
    # inert (the record would claim noise was on while the reference model
    # trained). Reject at load, on BOTH aux_input paths.
    noise = getattr(model, "aux_input_noise_std", 0.0)
    noise_values = noise if isinstance(noise, tuple) else (noise,)
    if any(v < 0 for v in noise_values):
        raise ConfigError(
            f"[model] aux_input_noise_std entries must be >= 0 "
            f"(batch-std-relative noise scale, ADR-0061); got {noise}"
        )

    # ADR-0061: the stability knobs act on the state input; without one they
    # are silently inert, so reject the combination loudly instead.
    if not getattr(model, "aux_input", False):
        if any(v != 0 for v in noise_values):
            raise ConfigError(
                "[model] aux_input_noise_std requires aux_input=true "
                "(ADR-0061: the knob perturbs the state input)"
            )
        if getattr(model, "aux_input_pushforward", False):
            raise ConfigError(
                "[model] aux_input_pushforward requires aux_input=true "
                "(ADR-0061: the chain feeds the predicted state back)"
            )

    # ADR-0060: the state-feedback input is autoregressive-only and k=1-only.
    # ADR-0062 narrows the TC rejection: the anchored flow map consumes the
    # anchor state THROUGH the TC formulation, so aux_input+time_conditioned
    # is accepted exactly when flow_map=true; plain TC still consumes no
    # evolving state and keeps the rejection.
    if getattr(model, "aux_input", False):
        if getattr(model, "time_conditioned", False) and not getattr(
            model, "flow_map", False
        ):
            raise ConfigError(
                "[model] aux_input=true is incompatible with "
                "time_conditioned=true (the TC scheme consumes no evolving "
                "state; ADR-0060) unless flow_map=true (ADR-0062)"
            )
        if frames_per_call != 1:
            raise ConfigError(
                "[model] aux_input=true requires frames_per_call=1 "
                f"(got {frames_per_call}); state feedback through k-frame "
                "bundles is out of scope (ADR-0060)"
            )

    # ADR-0062: the anchored flow map is a mode OF the TC scheme that consumes
    # the anchor state, so it requires both parents; its own knobs are
    # validated here so a fleet config fails at load, not mid-run.
    if getattr(model, "flow_map", False):
        if not getattr(model, "time_conditioned", False):
            raise ConfigError(
                "[model] flow_map=true requires time_conditioned=true "
                "(the flow map is Δt-conditioned TC querying; ADR-0062)"
            )
        if not getattr(model, "aux_input", False):
            raise ConfigError(
                "[model] flow_map=true requires aux_input=true "
                "(the anchor state is the scheme's interface; ADR-0062)"
            )
        if getattr(model, "aux_input_pushforward", False):
            raise ConfigError(
                "[model] aux_input_pushforward is incompatible with "
                "flow_map=true (the AR two-step chain has no meaning under "
                "re-anchored querying; ADR-0062)"
            )
        intervals = getattr(model, "flow_map_eval_intervals", ())
        if not intervals:
            raise ConfigError(
                "[model] flow_map=true requires a non-empty "
                "flow_map_eval_intervals (the re-anchoring m sweep; ADR-0062)"
            )
        if any(m < 1 for m in intervals) or any(
            b <= a for a, b in zip(intervals, intervals[1:], strict=False)
        ):
            raise ConfigError(
                "[model] flow_map_eval_intervals must be positive and "
                f"strictly increasing (ADR-0062); got {intervals}"
            )
        canonical = getattr(model, "flow_map_canonical_interval", 0)
        if canonical != 0 and canonical not in intervals:
            raise ConfigError(
                "[model] flow_map_canonical_interval must be 0 (= the first "
                "listed interval) or a member of flow_map_eval_intervals "
                f"(ADR-0062); got {canonical} with intervals {intervals}"
            )
        if getattr(model, "flow_map_max_dt", 0) < 0:
            raise ConfigError(
                "[model] flow_map_max_dt must be >= 0 (0 = no cap; "
                f"ADR-0062); got {model.flow_map_max_dt}"
            )
        # ADR-0063: chains need hop 1 >= 2, and an uncapped Δt would
        # enumerate O(T^3) triples — reject both at load, not at trainer
        # start (the loud-rejection precedent).
        if getattr(model, "flow_map_pushforward", False) and (
            getattr(model, "flow_map_max_dt", 0) < 2
        ):
            raise ConfigError(
                "[model] flow_map_pushforward requires flow_map_max_dt >= 2 "
                "(hop 1 spans two frames, and uncapped chains enumerate "
                f"O(T^3) triples; ADR-0063); got {model.flow_map_max_dt}"
            )
        # ADR-0063 amendment: the generation curriculum rides the chain.
        gens = getattr(model, "flow_map_pushforward_generations", 1)
        if gens < 1:
            raise ConfigError(
                "[model] flow_map_pushforward_generations must be >= 1 "
                f"(1 = plain two-hop chain; ADR-0063); got {gens}"
            )
        if gens > 1 and not getattr(model, "flow_map_pushforward", False):
            raise ConfigError(
                "[model] flow_map_pushforward_generations > 1 requires "
                "flow_map_pushforward=true (the curriculum deepens the "
                "chain; ADR-0063)"
            )
        # ADR-0064: structured heads / hinge comparator.
        sh = getattr(model, "flow_map_structured_heads", False)
        hinge = getattr(model, "flow_map_consistency_hinge", 0.0)
        if hinge < 0:
            raise ConfigError(
                "[model] flow_map_consistency_hinge must be >= 0 "
                f"(ADR-0064); got {hinge}"
            )
        if sh and hinge != 0.0:
            raise ConfigError(
                "[model] flow_map_structured_heads and "
                "flow_map_consistency_hinge are mutually exclusive "
                "(both hinges are identically zero on structured outputs; "
                "ADR-0064)"
            )
        if sh or hinge > 0:
            # Both ADR-0064 knobs consume the canonical channel INDICES
            # (deviator 0:3, peeq 3) and the benchmark's hardening curve —
            # review finding: the hinge must get the same load-time guards
            # as the structured heads (a wrong layout would train a
            # silently-wrong physics penalty; a short one IndexErrors
            # mid-run on the cluster).
            knob = "flow_map_structured_heads" if sh else "flow_map_consistency_hinge"
            # Effective layout: an omitted train.aux_fields falls back to
            # the benchmark's single default field (never the state block).
            layout = tuple(train_cfg.aux_fields or ())
            if not layout and spec is not None:
                layout = (spec.aux_field,)
            required = (
                "deviatoric_stress_2d",
                "effective_plastic_strain",
                "internal_energy",
                "density",
            )
            if layout != required:
                raise ConfigError(
                    f"[model] {knob} requires the "
                    f"canonical state block train.aux_fields = {required} "
                    f"(ADR-0064); got {layout}"
                )
            if spec is not None and spec.hardening_curve is None:
                raise ConfigError(
                    f"[model] {knob} requires a benchmark with a "
                    f"hardening_curve (sigma_y(peeq) table); benchmark "
                    f"{bench!r} has none (ADR-0064)"
                )
        # ADR-0063: the anchor-noise components are absolute working-unit
        # scales; a negative entry is a typo that would silently train the
        # reference model while the record claims noise was on.
        for knob in ("flow_map_anchor_noise_pos", "flow_map_anchor_noise_vel"):
            if getattr(model, knob, 0.0) < 0:
                raise ConfigError(
                    f"[model] {knob} must be >= 0 (absolute working-unit "
                    f"noise scale, ADR-0063); got {getattr(model, knob)}"
                )
        # ADR-0075 clause 3: the two-site decoder and what it needs.
        _validate_two_site(model, train_cfg, spec, bench)
    else:
        # Non-default flow-map knobs without flow_map=true would be silently
        # inert — reject loudly (ADR-0061 inert-knob precedent).
        # flow_map_anchor_time (default true) is inert by design and accepted
        # either way, so the mandatory default-valued TOML migration passes.
        if getattr(model, "flow_map_max_dt", 0) != 0:
            raise ConfigError(
                "[model] flow_map_max_dt requires flow_map=true (ADR-0062)"
            )
        if tuple(getattr(model, "flow_map_eval_intervals", ()) or ()) != ():
            raise ConfigError(
                "[model] flow_map_eval_intervals requires flow_map=true (ADR-0062)"
            )
        if getattr(model, "flow_map_canonical_interval", 0) != 0:
            raise ConfigError(
                "[model] flow_map_canonical_interval requires flow_map=true (ADR-0062)"
            )
        # ADR-0063 contraction knobs are flow-map-only.
        if getattr(model, "flow_map_pushforward", False):
            raise ConfigError(
                "[model] flow_map_pushforward requires flow_map=true "
                "(ADR-0063: the chain re-anchors on the model's own "
                "predictions)"
            )
        for knob in ("flow_map_anchor_noise_pos", "flow_map_anchor_noise_vel"):
            if getattr(model, knob, 0.0) != 0.0:
                raise ConfigError(
                    f"[model] {knob} requires flow_map=true (ADR-0063: the "
                    "knob perturbs the anchor kinematics)"
                )
        if getattr(model, "flow_map_pushforward_generations", 1) != 1:
            raise ConfigError(
                "[model] flow_map_pushforward_generations requires "
                "flow_map=true (ADR-0063)"
            )
        if getattr(model, "flow_map_structured_heads", False):
            raise ConfigError(
                "[model] flow_map_structured_heads requires flow_map=true (ADR-0064)"
            )
        if getattr(model, "flow_map_consistency_hinge", 0.0) != 0.0:
            raise ConfigError(
                "[model] flow_map_consistency_hinge requires flow_map=true (ADR-0064)"
            )
        if getattr(model, "two_site_decoder", "off") != "off":
            raise ConfigError(
                "[model] two_site_decoder requires flow_map=true (ADR-0075: the "
                "element state is carried across the anchor interface)"
            )

    return ResolvedRunConfig(
        family=family,
        model=model,
        train=train_cfg,
    )


def _validate_two_site(
    model: Any, train_cfg: TrainConfig, spec: Any, bench: str
) -> None:
    """ADR-0075 clause 3 load-time rules for ``two_site_decoder`` (flow map on)."""
    from .benchmarks.constitutive import (
        LAW_DECODERS,
        RETURN_MAP_STATE_CHANNELS,
        TWO_SITE_CHAIN_DECODERS,
        TWO_SITE_DECODERS,
    )

    decoder = getattr(model, "two_site_decoder", "off")
    if decoder not in TWO_SITE_DECODERS:
        raise ConfigError(
            f"[model] two_site_decoder must be one of {TWO_SITE_DECODERS} "
            f"(ADR-0075); got {decoder!r}"
        )
    if decoder == "off":
        return
    if getattr(model, "flow_map_structured_heads", False):
        raise ConfigError(
            f"[model] two_site_decoder={decoder!r} is incompatible with "
            "flow_map_structured_heads=true (ADR-0075 plan 3a scope)"
        )
    if getattr(model, "flow_map_pushforward", False):
        # ADR-0075 note 2026-11-11: the two-hop chain of ADR-0063 for the
        # head decoders. The direct return map derives its state from the
        # predicted kinematics and has no chain; the generation curriculum
        # is nodal only.
        if decoder not in TWO_SITE_CHAIN_DECODERS:
            raise ConfigError(
                f"[model] two_site_decoder={decoder!r} is incompatible with "
                "flow_map_pushforward=true (the two-hop chain is built for "
                f"{', '.join(TWO_SITE_CHAIN_DECODERS)}; ADR-0075)"
            )
        if getattr(model, "flow_map_pushforward_generations", 1) != 1:
            raise ConfigError(
                f"[model] two_site_decoder={decoder!r} is incompatible with "
                "flow_map_pushforward_generations > 1 (the two-site chain "
                "is the two-hop chain; ADR-0075)"
            )
    if getattr(model, "flow_map_consistency_hinge", 0.0) != 0.0:
        raise ConfigError(
            f"[model] two_site_decoder={decoder!r} is incompatible with "
            "flow_map_consistency_hinge (ADR-0075 plan 3a scope)"
        )
    if spec is None:
        return
    if spec.state_site != "element":
        raise ConfigError(
            f"[model] two_site_decoder={decoder!r} needs a benchmark that "
            f"declares state_site='element'; benchmark {bench!r} declares "
            f"{spec.state_site!r} (ADR-0075)"
        )
    layout = tuple(train_cfg.aux_fields or (spec.aux_field,))
    if layout != tuple(spec.state_channels):
        raise ConfigError(
            f"[model] two_site_decoder={decoder!r} requires train.aux_fields = "
            f"the benchmark's state_channels {tuple(spec.state_channels)} (the "
            f"nodal view is the projection of the state block; ADR-0075); got "
            f"{layout}"
        )
    if decoder in LAW_DECODERS:
        if tuple(spec.state_channels) != RETURN_MAP_STATE_CHANNELS:
            raise ConfigError(
                f"[model] two_site_decoder={decoder!r} requires the state layout "
                f"{RETURN_MAP_STATE_CHANNELS}; benchmark {bench!r} declares "
                f"{tuple(spec.state_channels)} (ADR-0075)"
            )
        if spec.constitutive_law is None:
            raise ConfigError(
                f"[model] two_site_decoder={decoder!r} requires the benchmark's "
                f"constitutive_law; benchmark {bench!r} has none (ADR-0075)"
            )


def _git_commit() -> str:
    """Short commit hash of the source tree this module runs from, or "unknown"."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


#: What ``model-best`` is selected on, recorded as ``run.checkpoint_selector``
#: (ADR-0077): the mean over validation cases of the pooled relative L2 of
#: displacement. A run record without the key was selected on validation
#: rollout position RMSE in millimetres (ADR-0028).
CHECKPOINT_SELECTOR = "val_rollout_rel_l2_displacement"


def resolved_config_dict(
    family: str,
    model: Any,
    train: TrainConfig,
    *,
    horizon: str = "full",
    eval_times: str = "native",
    n_particle_types: int,
    data_root: Path,
    definition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The nested ``config.json`` payload for one run (ADR-0032 §3, ADR-0035).

    Parameters
    ----------
    family : str
        Model-family registry key.
    model :
        The family's config instance (dataclass); its ``input_frames`` is the
        run's rollout seed count and equals the benchmark card's (ADR-0035).
    train : TrainConfig
        Schedule and loss weights; ``benchmark``/``seed`` are emitted under
        ``"run"``.
    horizon, eval_times : str
        The card's protocol values (ADR-0032 §4), recorded verbatim.
    n_particle_types : int
        As computed from the training trajectories.
    data_root : pathlib.Path
        Directory of canonical cases.
    definition : mapping or None
        For a benchmark loaded from a definition directory (ADR-0032 note,
        2026-11-06): its absolute path and the sha256 of its files, as
        :meth:`~structbench.benchmarks.BenchmarkSource.to_json_dict` gives
        them, recorded under ``run.definition``. ``None`` for a registered
        benchmark, which writes no such key.
    """
    run: dict[str, Any] = {
        "benchmark": train.benchmark,
        "seed": train.seed,
        "commit": _git_commit(),
        "checkpoint_selector": CHECKPOINT_SELECTOR,
    }
    if definition is not None:
        run["definition"] = dict(definition)
    return {
        "run": run,
        "model": {"family": family, **asdict(model)},
        "train": {k: v for k, v in asdict(train).items() if k not in _RUN_SOURCED},
        "protocol": {
            "input_frames": model.input_frames,
            "horizon": horizon,
            "eval_times": eval_times,
            "standard": True,
        },
        "n_particle_types": n_particle_types,
        "data_root": str(data_root),
    }


def read_run_record(config_path: Path) -> dict[str, Any]:
    """Read a run directory's ``config.json``, normalizing legacy records.

    Two legacy shapes are adapted so fleet-era checkpoints stay evaluable:

    * **Pre-0032 flat records** ``{"benchmark", "gns", "train", ...}`` (no
      ``model``/``protocol`` block) are lifted to the nested shape with
      ``family = "gns"``.
    * **Records that predate ADR-0035** name the history length ``window`` (in
      ``model``, or flat in ``gns``); it is renamed to ``input_frames``.
    * **Records that predate ADR-0053** name the mesh-family history via the
      ``velocity_history`` boolean; it is mapped to the ``history_frames`` count
      (``False`` → 0, ``True`` → ``input_frames - 1``) and the stale key dropped,
      so old MGN/Transolver/GeoFLARE checkpoints rebuild the identical feature
      width against the current dataclasses.

    Either way the historical input window becomes both ``model.input_frames``
    and ``protocol.input_frames`` — a legacy run seeded its rollout with its
    window, which is exactly the ADR-0035 rule — so evaluation reproduces how
    the checkpoint was trained.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"missing run config: {config_path}")
    record = json.loads(config_path.read_text(encoding="utf-8"))
    if "model" in record:
        model = dict(record["model"])
        if "window" in model and "input_frames" not in model:
            model["input_frames"] = model.pop("window")
        if "velocity_history" in model and "history_frames" not in model:
            vh = model.pop("velocity_history")
            model["history_frames"] = (model.get("input_frames", 1) - 1) if vh else 0
        record["model"] = model
        proto = dict(record.get("protocol") or {})
        if "init_frames" in proto and "input_frames" not in proto:
            proto["input_frames"] = proto.pop("init_frames")
        # Always attach a (possibly empty) protocol block so downstream
        # record["protocol"].get(...) never KeyErrors on a malformed record.
        record["protocol"] = proto
        return record
    # Minimal legacy records (e.g. viz-only) may lack the "gns" section; real
    # pre-0032 run dirs always carry it. Window 11 was the only pre-0032
    # default in use.
    gns = dict(record.get("gns") or {})
    if "window" in gns and "input_frames" not in gns:
        gns["input_frames"] = gns.pop("window")
    train = dict(record.get("train", {}))
    return {
        "run": {
            "benchmark": record.get("benchmark", "taylor_impact_2d"),
            "seed": train.pop("seed", 0),
            "commit": "pre-0032",
        },
        "model": {"family": "gns", **gns},
        "train": train,
        "protocol": {
            "input_frames": gns.get("input_frames", 11),
            "horizon": "full",
            "eval_times": "native",
            "standard": True,
        },
        "n_particle_types": record.get("n_particle_types", 1),
        "data_root": record.get("data_root", ""),
    }
