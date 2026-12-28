# Solver Verification Gate: Taylor-Impact Rod

> **TEMPORARY PER-PR VERIFICATION DOCUMENT. NOT FOR MERGE.**
> Remove or archive this file before merging into `main`. It is not an ADR. It does not amend ADR-0066, ADR-0068 or ADR-0079, and it does not select or endorse a solver. A solver is admitted only through ADR-0079. This gate decides whether the evidence is good enough to start that process.

**The question this gate answers:** does the solver reproduce what a person running this Taylor-impact simulation should realistically expect, well enough to generate StructBench data?

Every rule below holds for this rod, at these speeds, with this material. A rule that does not bear on that question is not in the gate.

---

## 1. Scope

### 1.1 The two cases

| | Elastic twin | Copper rod |
|---|---|---|
| Purpose | Expose energy, contact and wave errors with no plasticity to hide them | Produce the data StructBench ships |
| Geometry | R = 5 mm, L = 20 mm (L/D = 2) | R = 5 mm, L = 40 mm |
| Material | E = 1000 MPa, ν = 0.3, ρ = 0.001 g/mm³ | E = 124 000 MPa, ν = 0.34, ρ = 0.00896 g/mm³, J2, σy = 200 + 500·PEEQ MPa |
| Speed | 10 m/s | 100 to 200 m/s, with pilots at 100, 150 and 200 |
| Wall | Rigid, flat, frictionless, 1 mm initial gap | Rigid, flat, frictionless |
| Duration | 0.8 ms, history every 0.5 µs or finer | 0.4 ms, fields and history every 1 µs (401 frames) |
| Deliverable | History only | Fields, history, `final_length`, `face_radius` |

Units are g, mm, ms, N, MPa and mJ. `Nz` is the number of elements along the rod. `E0` and `P0` are the initial kinetic energy and momentum.

| Exact mass | Elastic twin | Copper rod |
|---|---|---|
| 2D, 1 rad sector, `½ρR²L` | 0.25 g | 4.48 g |
| 3D wedge, chord angle Δθ, `½ρR²L·sin(Δθ)` | 0.0087248742 g at 2°, 0.0217889357 g at 5° | 0.1563497452 g at 2° |

### 1.2 What the gate rests on

**Layer 1. Ideal physics.** These hold for the true rod:

- Mass is constant, and wall impulse equals the change in momentum.
- Total energy closes, and nothing creates energy.
- Stress stays on or inside the yield surface, PEEQ never falls, and plastic work accounts for the energy the rod keeps.
- The rod does not pass through the wall, and it stays axisymmetric.
- A faster impact gives a shorter rod, a wider face and a larger share of plastic work.

One-dimensional bar theory gets the elastic rebound wrong. It predicts a restitution near 1 and an undisturbed rod. A rod with L/D = 2 is too short for that. Pochhammer-Chree dispersion leaves part of the energy in vibration, so a perfect lossless solver returns **COR = 0.865**. Its strain energy never drops below about **3.3 to 4.9% of E0** after rebound. A test that demands COR ≥ 0.90 and residual strain energy below 2% rejects the right answer.

**Layer 2. What users rely on.** People use `final_length`, `face_radius`, energy closure, and the displacement, velocity, stress and PEEQ fields. A surrogate also needs a clean response across 100 to 200 m/s, with no locking bias that changes with speed. These are noise for that purpose: `peak_peeq` at the singular corner, wall-force spikes sampled at 1 µs, `node/acceleration`, and the names a solver gives its energy accounts.

**Layer 3. What explicit solvers do.** These are the known mechanisms behind most false passes and false failures:

- A kinematic wall stops the face nodes in one step and removes `1/(2Nz)` of E0. This is a mesh effect, not a defect. A penalty wall stores energy in the contact springs instead (`E_con,el`).
- Penalty contact rings at about 1.2 cycles/µs. A force sampled every 1 µs aliases that ringing and cannot be integrated.
- Plastic flow keeps volume constant, and some elements cannot follow it, so they lock. Full integration does this (`C3D8`, `CAX4`). So does `HEPH Isolid=24` when `Icpre=0`, because that default resolves to 3, which applies no pressure relief. `CAX4R`, `C3D8I` and `HEPH Icpre=2` are the unlocked options.
- Bulk viscosity and hourglass work can sit inside internal energy, where a total-energy check cannot see them.
- Time-integration damping, mass scaling and contact-spring scaling can change the answer silently.
- A process can exit 0 with NaN in its results.

---

## 2. Protocol

### 2.1 Verdicts

| Verdict | Meaning |
|---|---|
| `PASS` | The evidence exists and meets the limit |
| `FAIL` | The evidence exists and breaks the limit |
| `NOT ASSESSABLE` | The evidence is missing, too thin or stopped early. This never counts as a pass |
| `DIAGNOSTIC` | Logged for interpretation. It cannot fail a run |

A run passes when every check that applies to it is `PASS`. One `FAIL` fails the run or a channel, as stated in the rule. With no `FAIL` but at least one `NOT ASSESSABLE`, the run has zero violations and is still `NOT ASSESSABLE`.

**Channel rejection.** Some rules reject one output and leave the rest of the run valid. A run with a rejected channel can support a claim about its other channels. It cannot be shipped with the rejected channel in it.

### 2.2 One formulation

The elastic twin and the copper rod must use the same element, integration and pressure option, contact method, kinematic frame and wedge angle. An elastic pass earned by one formulation says nothing about another.

### 2.3 Locked quantities

| Quantity | Definition |
|---|---|
| `final_length` | `np.ptp(z)` over **all** specimen nodes at t = 0.4 ms. Axis-only length is a different quantity |
| `face_radius` | `max(r)` over the impact-face nodes at t = 0.4 ms |
| Element block | One 2D quad block named `"solid"` in (r, z) |
| Stress order | `[rr, zz, tt, rz]`. If stored in six slots, the last two are zero |

### 2.4 Measurement rules

- **Contact** runs from the first to the last sample with wall force above 0.1% of its peak. The last such sample is the separation time.
- **After rebound** means whole 0.040 ms windows (one wave round trip in the elastic twin) starting at separation. For copper it means every frame later than 10 µs after separation.
- **Momentum** uses the solver's own nodal masses. The slope of the mass-weighted mean displacement is an equivalent measure.
- **A wall-force record may be cumulative impulse.** Establish which one it is before integrating it.
- **Shared evidence.** A rerun that writes force at every increment may supply the impulse for its parent run, if the decks differ only in output requests and the force records agree to 0.1% of peak.

---

## 3. Tier 0: is the run usable?

Hard, per run. The last column says what a failure rejects.

| ID | Applies to | Requirement | Rejects |
|---|---|---|---|
| **T0.1** Clean completion | Both | Exit code 0. No `*ERROR` and no constitutive failure in the log. No NaN or Inf in any stored array. Elastic history reaches 0.8 ms within one output interval. Copper has a stored field frame at 0.4 ms, within 1% of an output interval. A run that was deliberately stopped early is `NOT ASSESSABLE` here | Run |
| **T0.2** True mass | Both | Printed mass matches the exact mass in 1.1 to 1e-5. Added mass is zero unless requested, and never above 0.1%. A relative change below 1e-10 is roundoff. No contact-spring scaling message in the log | Run |
| **T0.3** Canonical export | Copper | One 2D `"solid"` block. Stress in `[rr, zz, tt, rz]`. 401 field frames and 401 ledger samples on one uniform 1 µs clock, each within 1% of an interval. Quantities as locked in 2.3. A channel the solver did not print is left out, never filled with zeros. `node/acceleration` is optional | Export |

---

## 4. Tier 1: does the run obey the physics of this rod?

Hard, per run.

### I1.1 Energy closes (both cases)

Ledger: `L(t) = (KE + IE + E_hourglass + E_con,el + any other separate dissipation) / E0 − 1`.

| Part | Limit |
|---|---|
| Creation | `max L ≤ +0.1%` |
| First contact, kinematic wall | Loss = `1/(2Nz)` ± 0.15% of E0, and it halves when Nz doubles |
| First contact, penalty wall | No allowance |
| Drift from 2 µs after first contact | At most 1.0% of E0, measured from the allowance above |
| Elastic twin only | Slope of `KE + IE + E_con,el` after rebound at most 0.2% of E0 per ms |

*Why 0.1% for creation.* A clean penalty solver with a converged time step overshoots by up to 0.07% while the contact springs exchange energy. When the contact time step was too large, the same solver created 0.38% or more. The limit sits between them. Loss has a wider limit because a real scheme can dissipate, and nothing in this problem can create energy. A 1% energy error moves both shipped quantities by about 0.2%.

*Rejects:* run.

### I1.2 Impulse equals momentum change (both cases)

- After rebound, momentum stays within ±0.1% of P0.
- Wall impulse, from a cumulative channel or a force written at every increment, matches the momentum change to 0.5%.
- An instantaneous penalty force thinned to the output clock is `NOT ASSESSABLE`. The momentum record gives the average force over an interval, `(P[k+1] − P[k])/Δt`, and is the channel to ship in that case.

*Rejects:* run. If the only fault is thinning, the force channel is left out.

### I1.3 The wall is solid and lets go (both cases)

- No node passes the wall by more than **5e-4 L**. That is 0.010 mm for the elastic twin and 0.020 mm for copper.
- Elastic contact lasts 0.038 to 0.048 ms.
- From 5 µs after separation, wall force stays below 0.1% of its peak.

*Why 5e-4 L.* Penetration matters through what it does to the face. In a clean penalty solver at 150 m/s, 0.015 mm of penetration moved `face_radius` by 0.3%, 0.046 mm by 0.6% and 0.081 mm by 1.4%. The limit is a fixed length because a limit tied to element size tightens as the mesh is refined and would fail a good solver for refining.

*Rejects:* run.

### I1.4 The elastic rod rebounds like this rod (elastic twin)

- **COR is between 0.845 and 0.885.** The lossless value is 0.865. The width covers the kinematic and penalty walls at usable meshes.
- **Virial excess is between −1.0% and +5.0%.** In free vibration the mean strain energy equals the mean vibrational kinetic energy. Anything left over in IE is heat.

  `Δvir = (mean(IE) − mean(KE − P²/2M)) / E0`, averaged over the after-rebound windows.

Both are required. In a clean solver, default bulk viscosity turned 5.9% of E0 into heat at 16×64 and 4.7% at 32×128, while COR moved by less than 0.001. COR alone cannot see it. The cap therefore accepts default viscosity only on a mesh fine enough to limit the heat. Log Δvir over the second half of the windows too, because it creeps upward when viscosity is active.

*Rejects:* run.

### I1.5 Plasticity is admissible and the element does not lock (copper)

- `max(σvm/σy) ≤ 1.001`.
- No element's PEEQ falls by more than 1e-4 between frames.
- `(IE − W_pl)/E0`, averaged after rebound, is between −0.1% and **+1.0%**. A clean solver keeps about 0.1% as elastic energy. Use the solver's plastic work. If it prints none, use `W_pl = ∫(200·PEEQ + 250·PEEQ²) dV`, which is exact for this hardening law.
- After rebound, `max(|p|/σy) ≤ 1.5` at integration points.

The last two find locking, and each covers the other's blind spot. Locked full integration passes the energy test and shows pressure of 4.3 σy at integration points, against 1.2 or less for an unlocked element. Averaging over the element hides that pressure. A one-point element has no such pattern to show, and its locking appears as excess energy in IE.

*Rejects:* run.

### I1.6 The rod stays axisymmetric (copper)

- **Shear.** Rotate stress into the wedge mid-plane and average over each element. The components that the 2D export drops, `|σrθ|` and `|σzθ|`, are at most 1e-3 σ0 (0.2 MPa) in every frame. *Rejects:* the stress channel.
- **Front and back.** Paired nodes on the two wedge faces agree in u_r and u_z to 1e-3 R (0.005 mm). *Rejects:* the nodal fields.

A 2D axisymmetric element meets both by construction.

### I1.7 The mesh does not oscillate (both cases)

- **Hourglass work** is at most 2.0% of E0 for reduced integration. It does not apply to full integration. A one-point element that prints exactly zero has booked the work inside IE, so the zero is not evidence. Δvir and `IE − W_pl` then carry the check. *Rejects:* run.
- **Checkerboard velocity**, elastic twin only: `C_cb ≤ 0.20`, where `C_cb` is the RMS after rebound of `max |v[i−1] − 2v[i] + v[i+1]| / (4 v0)` across the radius, taken at the face and at mid-length, larger of the two. *Rejects:* the velocity channel.

*Why 0.20 and not 0.05 or 0.12.* Waves focus on the axis of an undamped rod, and this measure picks that up. A lossless kinematic solver gives 0.08 to 0.12. A lossless penalty solver gives 0.11 to 0.17, and with an unlocked element the value does **not** fall between 4×16 and 32×128. So a value above 0.12 that persists under refinement is not proof of a defect. The old limit of 0.05 could only be met with bulk viscosity on. A run with no hourglass control reached 8.4. Four of six reference runs that created energy also exceeded 0.20, and I1.1 catches all six. Plastic flow removes the pattern in copper.

---

## 5. Tier 2: does the configuration hold up?

Hard, per configuration. These need a set of runs.

| ID | Requirement |
|---|---|
| **C2.1** Zero-Poisson twin | The elastic twin with ν = 0 has no dispersion, so it must behave like a bar. COR ≥ 0.985 at 32×128 and ≥ 0.975 at 16×64. Minimum IE after rebound ≤ 1.5% of E0. Clean separation |
| **C2.2** Mesh convergence | Copper at 150 m/s on three nested meshes, such as 6×48, 12×96 and 24×192. The last halving changes `final_length` and `face_radius` by at most 1.0% each. Convergence is monotone with order p ≥ 0.8. Over that halving, pooled L2 field differences (`convergence.field_errors`) are at most 1% for displacement, 3% for PEEQ and 5% for von Mises stress. Stress is compared only up to separation |
| **C2.3** Time step | Halving `dt_scale` from 0.5 to 0.25 changes both quantities by at most 0.5% |
| **C2.4** Speed sweep | At 100, 150 and 200 m/s, `final_length` strictly falls, and `face_radius` and `W_pl/E0` strictly rise. No run crashes or produces NaN. The `face_radius` bias against C2.6 changes by at most 0.5 percentage points across the sweep |
| **C2.5** Wedge angle and wall loss | Going from 2° to 5° changes `final_length` and `face_radius` by at most 0.5% (COR on the elastic twin). With a kinematic wall, the first-contact loss follows `1/(2Nz)` on at least two meshes. The wedge part does not apply to 2D |
| **C2.6** Reference accuracy | `final_length` within 1.0% and `face_radius` within 1.5% of the table below |

| Speed | `final_length` | `face_radius` |
|---|---|---|
| 100 m/s | 34.625 mm | 6.46 mm |
| 150 m/s | 30.42 mm | 7.50 mm |
| 200 m/s | 26.33 mm | 8.68 mm |

These values are **provisional**. Two independently written axisymmetric codes agree on them to 0.07% in length and 0.2% in radius. Neither is an admitted solver. Replace them with Abaqus/Explicit values once Abaqus itself passes Tiers 0 to 2.

Two limits depend on conditions, because without them a correct solver fails:

- **C2.1.** The lossless kinematic wall gives COR 0.983 at 16×64 and 0.990 at 32×128, so 0.985 applies only at the finer mesh.
- **C2.2 stress.** After rebound the stress field is mostly elastic ringing. A clean undamped solver differs by 5.3% over the whole run and by 3.7% up to separation. A locked element differs by 6.3% up to separation.

---

## 6. Tier 3: diagnostics

Log these. They never fail a run.

| Diagnostic | Why it cannot gate |
|---|---|
| `peak_peeq` | It sits at a singular corner and rises with refinement |
| Peak wall force at 1 µs | It depends on where the sample lands on the contact ringing |
| Minimum IE after rebound, ν = 0.3 | The lossless range is 3.3 to 4.9%. Δvir separates vibration from heat |
| `node/acceleration` | It is dominated by step-to-step noise, and users do not need it |
| Separate energy sub-accounts | Solvers divide the same energy differently |
| Penetration over element size | Useful for contact tuning. The gate uses 5e-4 L |
| Runtime | It is a cost, not a correctness result |

---

## 7. Evidence needed for admission

A configuration is ready for ADR-0079 when one unchanged formulation has `PASS` on every applicable check in Tiers 0 to 2. `NOT ASSESSABLE` blocks admission in the same way as `FAIL`. The smallest run set is:

| Runs | Covers |
|---|---|
| Elastic, 16×64 and 32×128 | T0, I1.1 to I1.4, I1.7, wall-loss scaling |
| Elastic, ν = 0, 32×128 | C2.1 |
| Copper, 12×96 at 100, 150 and 200 m/s | T0, I1.1 to I1.3, I1.5, I1.6, C2.4, C2.6 |
| Copper, 6×48 and 24×192 at 150 m/s | C2.2 |
| Copper, 12×96 at 150 m/s, `dt_scale` 0.25 | C2.3 |
| Copper, 12×96 at 150 m/s, 5° wedge (3D only) | C2.5 |

That is nine runs in 2D and ten in 3D.

**The limits are frozen from this version.** They were set with the archived runs in view, so scoring the archive shows what the gate catches. It does not prove that the gate generalises. New runs are the real test.

**Storage.** Keep each run under `scratch/solver-eval/<solver>/<date>/<run_id>/` with `input/`, `logs/`, `history/`, `fields/` and `summary.json`, plus one row in the master CSV. Leave a cell blank when a value was not measured. Never keep the only copy in `/tmp`, and remove licence and host details before committing a log.

---

## 8. What changed

| Old check | Problem | Now |
|---|---|---|
| 6a: COR ≥ 0.90 | Came from bar theory. The true value is 0.865, so every correct solver failed | I1.4: COR 0.845 to 0.885 |
| 6b: residual IE < 2% | A lossless rod keeps 3.3 to 4.9% as vibration | I1.4: virial excess, −1% to +5%. The IE minimum is a diagnostic |
| 6b: momentum within 0.05% | Tighter than history sampling and nodal mass lumping can support | I1.2: ±0.1% of P0 with the solver's own masses |
| 5b: checkerboard < 0.05 | Undamped wave focusing alone gives 0.08 to 0.17 | I1.7: C_cb ≤ 0.20 |
| 5a: hourglass < 1% | Accepted a printed zero from elements that book the work in IE | I1.7: ≤ 2.0%, and a zero from a one-point element is not evidence |
| 7a: impulse within 1% | Applied to thinned penalty force, where the error is sampling | I1.2: 0.5% on cumulative or every-increment records, otherwise `NOT ASSESSABLE` |
| 1a, 1b, 2, 3, 4a, 4b | Six overlapping energy and momentum tests. None separated creation from loss, or used `1/(2Nz)` as a prediction | I1.1 and I1.2 |
| 4c: leak < 0.5%/ms | Too loose for an elastic rod in free flight | I1.1: 0.2%/ms |
| 7b: force after separation | Sound | Kept in I1.3 |
| No penetration check | A rod could sink 1.5 mm into the wall unseen | I1.3: 5e-4 L |
| No locking check | A face radius 7% too small could pass | I1.5 and C2.6 |
| `yield_saturation_min ≥ 0.5` | Tests that yielding happened, not that stress is admissible | I1.5: `σvm/σy ≤ 1.001` |
| `plastic_dissipation_excess_max` needing a printed value | Punished solvers that print no plastic work | I1.5: rebuild `W_pl` from PEEQ |
| `out_of_plane_shear_max == 0` | Exact zero is impossible after projecting a 3D wedge | I1.6: ≤ 1e-3 σ0, channel rejection |
| Exact match of 16 declared fields | Failed sound physics over optional accounts and acceleration | T0.3 covers what is shipped. The rest is Tier 3 |
| Exit code taken as completion | One run exits 0 with NaN from 0.016 ms | T0.1 |
| Length on axis nodes for one solver and all nodes for the other | The two differ by up to 0.4% | 2.3: all nodes |
| Elastic at 5°, copper at 2° | The two passes came from different formulations | 2.2: one formulation |
| No reference values, no speed-trend check | A smooth, converged, wrong answer could pass | C2.4 and C2.6 |
| Tracks A to C, 7-unit fast path, decision matrix, five audits | Process, and most of it repeated the checks | Sections 3 to 7 |
| Pass or fail only | Missing data was scored as a failure or left blank | Four verdicts and channel rejection |
