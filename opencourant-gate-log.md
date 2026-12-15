# OpenCourant elastic gate log

Dr Li, 16 Dec 2026. Stay on OpenCourant until the middle of next week (about 23 Dec 2026). Switch to CalculiX only if, after the tries below, more than about 1% of the energy is still unaccounted for. CalculiX is mainly implicit. Do not treat it as a drop-in replacement. The separate CalculiX pass is on hold.

## Already run

- [x] Run A, original deck in review-only/elastic-rod. Rod rebounded. Energy 12.5 to about 11.58 (gap about 0.92). Hourglass about 0.57. About 0.35 in no named bucket. Contact energy on that run was 0. Wall force integral over the whole window about -0.53 against a momentum change of about +4.64. During contact the integral was about -0.042. The force then froze near -1.87 after the rod had left.
- [x] Run B, hit-face nodes removed from the boundary-condition groups. Warning 312 gone. Same failure: rebound yes, energy still about 7% down, wall push still wrong.
- [x] Deck facts the retries start from: /PROP/SOLID Isolid 0, hourglass coefficients qa qb h all 0, engine /DT scale 0.9 and Tmin 0, wall is /RWALL/PLANE, units g mm ms, mass 0.25, speed 10.

## Retries

| id | change | what to record | status |
| --- | --- | --- | --- |
| 1 | Hourglass. Rerun with a fully integrated 2D element, or with hourglass control changed. This is an element setting, not yet a solver failure. | Hourglass energy, the unnamed remainder, and whether the 0.57 pile shrinks. | not started |
| 2 | The remaining 0.35. On the energy output, check whether wall contact energy is inside the totals being read, whether any default numerical damping is on, and the time-step scale (the current file uses 0.9). | Each answer. | not started |
| 3 | Second wall. After 1 and 2, rerun with a different rigid-wall type in OpenCourant. Dr Li called this the plan's first fallback. | The wall type and the same energy numbers. | not started |
| 4 | Momentum. For every run, integrate the wall force over the contact time only, not over a force that stays stuck after separation. Compare that integral to the change in axial momentum, in the same units. | Both numbers and whether the force returns to 0 after the rod leaves. | not started |

## Each run records

- input file path
- energy output path
- rebound yes or no
- energy start and end
- hourglass
- contact energy
- damping note
- dt scale
- wall type
- contact-window impulse
- momentum change
- force after separation

## Send

Dr Li asked for the input file and the energy output of these runs. Not this commit.

The next pass may automate these retries. This commit only writes the list.
