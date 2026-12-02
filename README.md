# PlumeNav

**Autonomous UAV localisation and quantification of methane leaks.** A UAV with an in-situ
CH₄ analyser and an anemometer has to find a leak and measure its emission rate in a meandering
wind. PlumeNav does this with Bayesian source term estimation (a resample-move particle filter
over position, release height, emission rate and wind-direction bias) and information-driven
path planning. Planning runs on both multirotor and fixed-wing aircraft (L1 guidance, bank
limits), and is evaluated against reactive search, an exhaustive survey and the
industry-standard mass-balance flux method on an intermittent plume simulator.

<p align="center">
  <img src="docs/figures/mission_multirotor.gif" width="520" alt="Infotaxis mission: the multirotor flies to where the plume must be, picks it up, works upwind and stops once the posterior is tight">
</p>
<p align="center"><sub>A typical infotaxis mission: the benchmark run closest to the median search time (seed 1025). Orange is the instantaneous CH₄ field at 5 m, blue dots are posterior samples of the leak position, the blue ellipse is 2σ and the star is the true leak. The search stops itself after 2.8 min, 2.1 m from the leak. Q is estimated at 13.7 kg/h (90 % interval 11.0-16.7) against 18.5 kg/h true, one of the cases where the interval is too narrow.</sub></p>

## Why this problem

Methane traps about 80 times more heat than CO₂ over 20 years, and a small number of large
leaks dominate emissions from oil and gas sites. Drones with in-situ analysers are now a
routine way to find and size these leaks. The hard part is the data, not the drone:

- **The plume is intermittent.** A sensor where the *mean* concentration is high often reads
  pure background, then a puff arrives at three times the mean. A time-averaged dispersion
  model never matches an individual reading.
- **The wind meanders**, so the plume swings across the area. A few degrees of error in the
  mean wind direction puts the predicted plume tens of metres off at a few hundred metres
  range.
- **The aircraft must decide in flight** where to go next and when it knows enough to stop,
  within one battery. A fixed-wing cannot stop or turn on the spot to take a second look.

## What is in here

| | |
|---|---|
| **Truth simulator** | Lagrangian puff model with OU wind meander, per-puff drift and small puffs. Its hour-long average matches the Gaussian plume to 2-5 %, while 1 s readings fluctuate from background to 2.7 times the mean. The estimator never sees data from its own model ([validation](docs/figures/truth_model.png)). |
| **Forward model** | Gaussian plume, Briggs/Pasquill dispersion, ground reflection, finite source size. Mass conservation is unit-tested. |
| **Estimator** | 4000-particle resample-move SMC over `(x, y, h, log₁₀Q, δφ)`, with adaptive tempering of decisive readings, a variance-stabilised robust likelihood and correlation-aware tempering. |
| **Planner** | Infotaxis: Monte Carlo mutual information with common random numbers, candidates rolled out through the vehicle's own guidance, and a global information map when nothing nearby is informative. Also Entrotaxis, cast-and-surge, a lawnmower survey and a mass-balance curtain. |
| **Vehicles** | Multirotor (speed and acceleration limits) and fixed-wing (coordinated turns, 30° bank limit, roll lag, wind drift, PX4-style L1 path following). |
| **Evaluation** | Paired Monte Carlo benchmark on held-out seeds, 6 estimator ablations, model-validation figures and 49 tests in CI. |

The method, equations and design decisions are written up in [`docs/method.md`](docs/method.md).

## Results

All numbers come from 50 scenarios per platform. They were drawn from seeds 1000-1049, which
were never looked at during development; parameters were tuned on seeds 1-16. Every strategy
flies the same scenarios through the same plume realisation, so comparisons are paired.
Commands to reproduce them are under [Quick start](#quick-start).

<p align="center"><img src="docs/figures/benchmark_localisation.png" width="900" alt="Share of missions with the leak localised versus flight time, per strategy and platform"></p>

**Multirotor, 300 m site, 1-30 kg/h** (50 scenarios; success radius 10 m, flight budget 15 min)

| strategy | localised (95% CI) | confidently wrong | time to localise | error when localised | final error, all missions | Q error | Q within 2x | 90% CI covers Q | flight distance |
|---|---|---|---|---|---|---|---|---|---|
| Infotaxis | 94% (84–98) | 6% | 169 s | 2.8 m | 3.1 m | x1.15 | 98% | 72% | 0.7 km |
| Entrotaxis | 40% (28–54) | 10% | 353 s | 4.0 m | 5.3 m | x1.11 | 100% | 65% | 2.8 km |
| Cast & surge | 30% (19–44) | 4% | 518 s | 4.1 m | 7.9 m | x1.16 | 100% | 60% | 3.9 km |
| Lawnmower | 0% (0–7) | 2% | – | – | 11.8 m | x– | – | – | 4.4 km |
| Mass balance | n/a (rate only) | – | – | – | – | x1.31 | 72% | – | 1.8 km |

**Fixed-wing, 1 km block, 30-400 kg/h** (50 scenarios; success radius 40 m, flight budget 30 min)

| strategy | localised (95% CI) | confidently wrong | time to localise | error when localised | final error, all missions | Q error | Q within 2x | 90% CI covers Q | flight distance |
|---|---|---|---|---|---|---|---|---|---|
| Infotaxis | 86% (74–93) | 12% | 206 s | 12.4 m | 13.5 m | x1.07 | 100% | 93% | 3.6 km |
| Entrotaxis | 90% (79–96) | 6% | 228 s | 10.1 m | 10.4 m | x1.08 | 100% | 87% | 4.2 km |
| Cast & surge | 70% (56–81) | 0% | 1027 s | 10.3 m | 10.9 m | x1.13 | 100% | 94% | 23.7 km |
| Lawnmower | 16% (8–29) | 0% | 1132 s | 18.8 m | 22.7 m | x1.14 | 100% | 88% | 31.2 km |
| Mass balance | n/a (rate only) | – | – | – | – | x1.23 | 79% | – | 8.2 km |

**What the numbers say**

- **Multirotor: infotaxis is the only strategy that reliably finishes on one battery.** It
  localises 94 % of leaks (95 % CI 84-98 %) in a median 2.8 min, with a median error of 2.8 m,
  flying 0.7 km. Entrotaxis manages 40 % and cast-and-surge 30 %. In all 27 scenarios where
  infotaxis and Entrotaxis disagree, infotaxis is the one that succeeds (paired McNemar test,
  p ≈ 10⁻⁸). The lawnmower survey never reaches a confident answer within 15 min, though its
  final estimate is still within 12 m (median).
- **Fixed-wing: the two information-driven planners tie.** Infotaxis localises 86 % and
  Entrotaxis 90 % of super-emitters, with 2 vs 4 discordant scenarios (p = 0.69). Both take a
  median 3.4-3.8 min. Cast-and-surge gets to 70 % but needs a median 17 min and 24 km of flight.
- **Quantification comes almost for free.** Once a searcher has localised the leak, its
  emission-rate estimate has a median error factor of 1.07-1.16. 98-100 % of infotaxis
  estimates are within a factor of 2. The mass-balance curtain, flown for this purpose alone,
  has a median factor of 1.23-1.31 and 72-79 % within 2x, with a tail of large
  under-estimates in stable air, where the plume passes below the lowest transect.
- **Where it fails.** 6 % (multirotor) and 12 % (fixed-wing) of infotaxis searches stop
  confidently but outside the success radius (11-21 m and 42-63 m away). On the multirotor the
  90 % interval for Q covers the truth in only 72 % of localised missions; on the 16
  development seeds it was 88 %. The intervals are still somewhat too narrow on short
  missions; on the fixed-wing coverage is 93 %. Both failure modes are consistent with the
  snapshot problem described under [Limitations](#limitations).

<p align="center"><img src="docs/figures/benchmark_quantification.png" width="900" alt="Estimated over true emission rate per strategy"></p>
<p align="center"><sub>Estimated / true emission rate. Searchers: missions that localised the leak; mass balance: every curtain. Bars are medians, the shaded band is a factor of 2, and values below ÷30 are drawn at ÷30.</sub></p>

<p align="center"><img src="docs/figures/strategies_multirotor.png" width="1000" alt="Four strategies flying the same scenario"></p>
<p align="center"><sub>The same scenario and plume for each searcher (seed 1025, the example mission above). The lawnmower, cast-and-surge and Entrotaxis all use the full 15 min without becoming confident. Infotaxis flies to the downwind side the global information map points to, picks up the plume, works upwind and stops after 2.8 min.</sub></p>

<p align="center"><img src="docs/figures/mission_fixedwing.png" width="1000" alt="Fixed-wing infotaxis mission"></p>
<p align="center"><sub>A typical fixed-wing mission (seed 1002, the run closest to the median search time): 18 m/s, 30° bank limit, L1 guidance. At 30 m the plume from a ground-level leak only becomes visible a few hundred metres downwind, so the aircraft finds it far from the source and works its way up with wide L1 turns.</sub></p>

### Estimator ablations

Multirotor, infotaxis, the same 50 scenarios. Each row removes one ingredient of the estimator.

| variant | localised (95% CI) | paired p vs full | confidently wrong | median time | median error | median Q bias | 90% CI covers Q |
|---|---|---|---|---|---|---|---|
| Full estimator (robust asinh likelihood, tempering 0.5, h and wind bias estimated, lag compensated) | 94% (84–98) | – | 6% | 169 s | 2.8 m | x0.90 | 72% |
| Gaussian likelihood, var = n² + (a·mu)² | 86% (74–93) | 0.34 | 14% | 142 s | 3.4 m | x0.91 | 67% |
| asinh likelihood without the miss/outlier mixture | 76% (63–86) | 0.022 | 24% | 146 s | 4.4 m | x0.85 | 50% |
| No likelihood tempering (independent 1 s readings) | 76% (63–86) | 0.022 | 22% | 154 s | 4.2 m | x0.93 | 71% |
| Release height fixed at 1.5 m | 82% (69–90) | 0.11 | 18% | 161 s | 3.6 m | x0.96 | 83% |
| Wind direction taken from the anemometer as is | 98% (90–100) | 0.62 | 2% | 180 s | 4.0 m | x0.96 | 78% |
| No sensor-lag compensation | 98% (90–100) | 0.5 | 2% | 169 s | 3.5 m | x0.92 | 69% |

*Paired p: exact McNemar test on localised / not localised over the same 50 scenarios. Median Q bias: signed median of estimated / true rate over localised missions.*

- **What the estimator needs:** the miss/outlier mixture and the likelihood tempering are
  each worth about 18 points of localisation rate (94 % vs 76 %, paired p = 0.022). Without
  them the filter becomes confident in the wrong place 22-24 % of the time instead of 6 %.
- **Suggestive, not significant:** estimating the release height (82 % when it is fixed,
  p = 0.11) and the variance-stabilised likelihood (86 % with the usual Gaussian, p = 0.34).
- **No measurable effect here:** the wind-bias state and sensor-lag compensation. The
  simulated anemometer bias is only 3°, and at 5 m/s the 0.6 s lag shifts readings by 3 m, so
  there is little for either to correct on a multirotor. Both are kept for larger mounting
  errors and faster aircraft, but this benchmark does not show they help.
- **Q bias is not the likelihood's doing.** Every variant estimates Q about 5-15 % low in
  the closed loop, the usual Gaussian included. The likelihood fix removes the likelihood's
  own bias (see below); the remaining low bias most likely comes from sampling snapshots of
  a meandering plume.

## How it works

```mermaid
flowchart LR
    subgraph world [Simulated world]
        W["Meandering wind<br/>(OU direction and speed)"] --> P["Puff plume<br/>(patchy, intermittent)"]
    end
    P -- "CH₄ at 10 Hz" --> S["Analyser<br/>lag + noise"]
    W -- wind --> A["Anemometer<br/>bias + noise"]
    S -- "1 s means at lag-corrected positions" --> E["SMC estimator<br/>x, y, h, Q, wind bias"]
    A -- "running mean wind" --> E
    E -- "posterior samples" --> PL["Planner<br/>expected information gain"]
    PL -- "candidate waypoints" --> R["Roll-outs through the<br/>vehicle's own guidance"]
    R -- "predicted measurement points" --> PL
    PL -- waypoint --> V["Multirotor or<br/>fixed-wing (L1)"]
    V -- position --> S
```

1. Every second the estimator assimilates a lag-corrected 1 s average of the CH₄ enhancement.
   The particles are hypotheses about where the leak is, how high, how strong, and how wrong
   the anemometer's mean wind direction is.
2. Every few seconds the planner draws 500 posterior samples, rolls 12 candidate waypoints
   through the vehicle's guidance, and simulates what each path would measure under each
   hypothesis. It flies the path with the largest expected information gain. If no nearby
   path is informative, it flies to the best spot on a coarse global information map.
3. The search stops when the posterior position spread is below 4 m (multirotor) or 15 m
   (fixed-wing) and the emission rate is pinned to about ±20 %. The answer is the posterior
   mean position plus the median and 90 % interval of Q.

## Quick start

```bash
pip install -e ".[viz]"          # numpy is the only hard dependency

# one mission, with a figure and an animation
plumenav run --platform multirotor --strategy infotaxis --seed 1025 --png mission.png --gif mission.gif
plumenav run --platform fixedwing  --strategy infotaxis --seed 1002

pytest -q                         # 49 tests, ~1 min
bash experiments/reproduce.sh     # every number in this README, ~1.5 h on 8 CPU threads
```

`plumenav run` prints the outcome as JSON: whether it converged, the time, the localisation
error, the estimated and true emission rate, the 90 % interval and the flight distance.

Nothing here needs a GPU. The heaviest part, the benchmark, is many independent CPU-bound
missions, so it parallelises across cores.

## Repository layout

```
plumenav/
  atmosphere.py   Pasquill-Gifford classes, Briggs sigma_y / sigma_z
  plume.py        Gaussian plume forward model (broadcasts over particles x receptors)
  puff.py         Lagrangian puff "truth" simulator
  wind.py         OU wind meander, anemometer, running wind estimate
  sensor.py       CH4 analyser (first-order lag, noise, background calibration)
  vehicles.py     multirotor and fixed-wing models, L1 guidance
  estimation.py   likelihoods and the resample-move SMC estimator
  planners.py     infotaxis / entrotaxis, cast and surge, lawnmower, mass-balance curtain
  massbalance.py  flux-plane emission estimate
  mission.py      closed-loop simulation and metrics
  scenarios.py    platform profiles and seeded scenario generation
  viz.py, cli.py  figures, animations, command line
experiments/      benchmark, model validation, figures, example missions, reproduce.sh
results/          benchmark CSVs, summary tables, validation numbers
docs/             method write-up and figures
tests/            unit, property and end-to-end tests
```

## Things that turned out to matter

Most of these came out of the development runs (seeds 1-16); the ablation table above tests
them on the held-out scenarios.

1. **Intermittency has to be in the likelihood.** A mean-plume model predicts a plume where the
   sensor, at that moment, sees background, and the other way round. With a plain Gaussian
   error model, one such reading can eliminate the correct hypothesis. The miss/outlier
   mixture is one of the two most important ingredients (94 % vs 76 % localised, p = 0.022).
2. **Correlated readings make the filter confidently wrong.** One-second readings of a
   meandering plume are not independent. Treating them as independent made the posterior
   shrink onto wrong answers, and shortening the averaging window made it worse. Tempering
   each reading's likelihood (β = 0.5) cuts confident-but-wrong stops from 22 % to 6 %
   (p = 0.022). The 90 % intervals for Q are still too narrow (72 % coverage on the
   multirotor), so this is a mitigation, not a cure.
3. **Myopic infotaxis gets stuck before it starts.** Launched outside every hypothesised plume,
   all nearby candidates predict pure background, the information gain is exactly zero, and the
   aircraft drifts along the fence. In development this wasted whole missions. A global
   information map with an information-rate criterion fixes it.
4. **One decisive reading can collapse a particle filter.** The first pass through the plume
   can make almost every particle negligible at once, leaving a zero-width interval for Q.
   Assimilating such a reading in tempered stages, with MCMC moves between them, removed these
   collapses.
5. **The textbook likelihood under-estimates emission rates.** The usual model
   `z ~ N(μ, n² + (aμ)²)` has a normalising constant that grows with μ, so it rewards
   predicting less. Even with a perfect plume model, the best fit is `Q·(√(1+4a²)−1)/(2a²)`,
   i.e. 22 % low at a = 0.6 ([figure](docs/figures/likelihood_bias.png), regression-tested).
   PlumeNav puts the model error in a variance-stabilising coordinate, `asinh(z/c₀)`, whose
   Jacobian does not depend on μ. In the closed loop this effect is masked by the snapshot
   bias (see the ablations).
6. **In stable air the release height cannot simply be assumed.** At a 5 m survey altitude a
   1.5 m and a 3 m release differ several-fold in predicted concentration. Fixing the height
   tripled confident-but-wrong stops in the ablation (18 % vs 6 %, p = 0.11).
7. **Mass balance fails where the plume is shallow.** The flux-plane method needs no
   dispersion model, but it extrapolates below the lowest safe transect. For a ground-level
   leak in stable air under a fixed-wing that cannot fly below 30 m, most of the plume is
   underneath the curtain, which produces the long tail of under-estimates in the
   quantification figure.

## Limitations

The simulator is meant to be hard in the ways that matter, but it is still a simulator:

- Wind is uniform in space, with meander modelled as a rotation of the whole flow. This is
  realistic over a few hundred metres and optimistic over a kilometre.
- Terrain is flat, with no buildings, a single continuous source and a stability class known
  to the estimator.
- Search planning is 2-D at a fixed altitude; only the mass-balance curtain uses altitude.
- A single pass samples one realisation of the meandering plume, which is narrower and offset
  from the time average. Short missions keep some position and rate error from this.
- **No field data yet.** The next steps are validation on a public controlled-release dataset,
  multiple sources, 3-D (altitude-aware) planning, and a ROS 2 / PX4 SITL bridge.

## References

Vergassola et al. 2007 (infotaxis), Hutchinson et al. 2018 (Entrotaxis), Farrell et al. 2002
(filament plume model), Briggs 1973 (dispersion coefficients), Park, Deyst & How 2004 (L1
guidance), Gilks & Berzuini 2001 (resample-move), Del Moral et al. 2006 and Jasra et al. 2011
(SMC samplers, adaptive tempering). Full citations are in [`docs/method.md`](docs/method.md).

## License

MIT
