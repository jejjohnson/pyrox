# Point Processes — Operators

Immutable `equinox.Module` process objects that bundle an intensity model with
sampling. Operators are pytrees, safe under `jit` / `grad` / `vmap`, and
delegate all math to the [primitives](point-process-primitives.md) — so an
operator is a convenience wrapper, never a separate implementation.

Use these when you want a process as a **reusable object** (fit it, sample
from it, check it); use the primitives when you want a single function inside
a larger model.

## Temporal processes

The full temporal family, from constant-rate Poisson through self-exciting
Hawkes. These are the operators that inherit the goodness-of-fit mixin, so
each exposes `residuals`, `goodness_of_fit`, and `compensator_curve` built on
the time-rescaling theorem.

::: pyrox_xtreme.point_processes.operators
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - HomogeneousPoissonProcess
        - InhomogeneousPoissonProcess
        - RenewalProcess
        - ExponentialHawkes
        - GeneralHawkesProcess
        - HistoryIntensityProcess
        - MarkedTemporalPointProcess
        - ThinningProcess
        - MarkovModulatedPoisson

## Panel-observed on–off sources

An on–off source with S held rate levels, seen only at satellite overpasses: the state $Z(t) \in \{0, 1, \dots, S\}$ is a continuous-time Markov chain (off, or on at level $Q_s$), the caller supplies each overpass's observation vector $e_{k,i} = p(\text{observation } k \mid Z(t_k) = i)$, and the exact forward filter gives the log-likelihood, the filtered state and the forecast that the source is on after a lag. It is also exported from `pyrox_xtreme.point_processes`.

::: pyrox_xtreme.point_processes.operators.onoff
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - OnOffRateSource

## Observation operators

Retentions for `ThinningProcess`. `AbstractRetention` is the retention protocol `(t, history=None, proposed_mark=None) -> p`; its subclasses compose by product with each other, with plain callables of that signature and with constants, so an overpass schedule and a probability of detection combine as `schedule * detection`.

::: pyrox_xtreme.point_processes.operators
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - AbstractRetention
        - ProductRetention
        - ScheduleRetention

## Spatial processes

Patterns on a rectangular domain with no time dimension. Diagnostics here are
function-based rather than methods — see `csr_ripleys_k` and friends in the
[primitives](point-process-primitives.md#diagnostics).

::: pyrox_xtreme.point_processes.operators
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - HomogeneousSpatialPP
        - InhomogeneousSpatialPP
        - MarkedSpatialPP

## Spatiotemporal processes

Events carrying both a location and a time, on $D \times [t_0, t_1)$ —
including the ETAS-style Hawkes process for spatially spreading contagion.

::: pyrox_xtreme.point_processes.operators
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - HomogeneousSpatioTemporalPP
        - InhomogeneousSpatioTemporalPP
        - MarkedSpatioTemporalPP
        - SpatioTemporalHawkes

## Building blocks

Components the processes above are assembled from: excitation kernels for
Hawkes, a piecewise-constant log-intensity for non-parametric IPP fits, and
the diagnostics bundle.

::: pyrox_xtreme.point_processes.operators
    options:
      merge_init_into_class: true
      show_root_heading: false
      show_root_toc_entry: false
      members:
        - ExponentialKernel
        - PiecewiseConstantLogIntensity
        - GoodnessOfFit
