"""Point processes for pyrox_xtreme.

Three layers, mirroring the rest of the package:

* :mod:`~pyrox_xtreme.point_processes.primitives` — pure functions (no
  equinox). These take a NumPyro Distribution as the
  inter-event / mark law where relevant; they never depend on
  the NumPyro Distribution base machinery (sample / log_prob / cdf
  is used directly).
* :mod:`~pyrox_xtreme.point_processes.operators` — ``equinox.Module``
  classes that bundle intensity specs with numerical defaults. The
  primary user-facing API.
* :mod:`~pyrox_xtreme.point_processes.distributions` — thin
  ``numpyro.distributions.Distribution`` wrappers around the
  operators so these processes can appear inside NumPyro models.

Families currently available:

* Homogeneous Poisson (``HomogeneousPoissonProcess``).
* Inhomogeneous Poisson (``InhomogeneousPoissonProcess``).
* Renewal (``RenewalProcess``) — any NumPyro inter-event distribution.
* Self-exciting Hawkes (``ExponentialHawkes``, ``GeneralHawkesProcess``).
* Read from the history by an encoder (``HistoryIntensityProcess``) — a state
  updated at each event, a recurrent cell for example.
* Marked (``MarkedTemporalPointProcess``) — ground × mark-distribution.
* Thinning (``ThinningProcess``) — base TPP × retention callable; the
  retention protocol ``AbstractRetention`` composes stages by product
  (``ScheduleRetention`` for overpasses and clouds).
* Markov-modulated Poisson (``MarkovModulatedPoisson``) — an on–off source
  with its persistency in closed form and the forward filter of its state.
* On–off source with held rate levels (``OnOffRateSource``) — the same chain
  with S emission levels, observed as a panel at satellite overpasses.

Padded-buffer invariant
-----------------------

Every padded event sequence in this package satisfies: **the mask is a
contiguous prefix** (``mask == [True]*n + [False]*(max-n)``) **and
padding times sit at the right edge of the window** (``T``; spatial
padding rows at ``domain.lo``). All samplers emit sequences in this
form — thinning-based samplers compact accepted events before
returning, and :func:`pad_events` builds it from observed times — and
consumers with sequential structure (``time_rescaling_residuals``,
``exp_hawkes_log_prob`` via its scan over buffer order,
``renewal_log_prob`` via gap differences) assume it. Hand-constructed
inputs with hole masks are supported only where a function explicitly
documents mask-robust behaviour.

The shared :class:`~pyrox_xtreme.point_processes._history.EventHistory`
pytree is the lingua franca for user-supplied retention and mark
callables: every family threads history through in the same shape so
user code need not know the underlying family.

Sample-result convention
------------------------

Every sampler returns a ``NamedTuple`` from
:mod:`~pyrox_xtreme.point_processes._results` —
:class:`SampleResult` ``(times, mask, n_events)`` for unmarked temporal
processes, :class:`MarkedSampleResult` ``(times, mask, marks)`` for
marked ones, and the spatial/spatiotemporal analogues. These unpack
positionally exactly like the tuples they replaced, are valid JAX
pytrees, and let wrapper operators dispatch on the result *type*
instead of shape/dtype heuristics. The ``n_events`` semantics are
family-specific and documented per sampler (HPP: uncapped event count;
thinning IPPs: uncapped candidate count; Hawkes: proposals consumed;
renewal and space-time Hawkes: retained events). ``sample_shape`` batching
exists only on the
temporal HPP; batch every other sampler with ``jax.vmap`` /
``equinox.filter_vmap`` over keys.

Operator architecture
---------------------

Cross-family operator surface lives once in
:mod:`~pyrox_xtreme.point_processes.operators._base`: the time-rescaling
diagnostics trio (``residuals`` / ``goodness_of_fit`` /
``compensator_curve``) in ``GoodnessOfFitMixin`` (families supply only
``_compensator_fn``), the live-``λ_max`` accessor in
``LiveIntensityMixin``, and the separable marked-process plumbing in
``SeparableMarkedPP``.
"""

from __future__ import annotations

from pyrox_xtreme.point_processes import distributions, operators, primitives
from pyrox_xtreme.point_processes._adapters import (
    constant_mark_distribution,
    constant_retention,
    time_varying_marks,
    time_varying_retention,
)
from pyrox_xtreme.point_processes._buffer import pad_events
from pyrox_xtreme.point_processes._domain import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes._integration import (
    cumulative_log_intensity,
    integrate_log_intensity,
)
from pyrox_xtreme.point_processes._integration_spatial import (
    integrate_log_intensity_spatial,
)
from pyrox_xtreme.point_processes._integration_spatiotemporal import (
    integrate_log_intensity_spatiotemporal,
)
from pyrox_xtreme.point_processes._results import (
    GoodnessOfFit,
    MarkedSampleResult,
    MarkedSpatialSampleResult,
    MarkedSpatiotemporalSampleResult,
    SampleResult,
    SpatialSampleResult,
    SpatiotemporalSampleResult,
)
from pyrox_xtreme.point_processes.operators.onoff import OnOffRateSource


__all__ = [
    "EventHistory",
    "GoodnessOfFit",
    "MarkedSampleResult",
    "MarkedSpatialSampleResult",
    "MarkedSpatiotemporalSampleResult",
    "OnOffRateSource",
    "RectangularDomain",
    "SampleResult",
    "SpatialSampleResult",
    "SpatiotemporalSampleResult",
    "TemporalDomain",
    "constant_mark_distribution",
    "constant_retention",
    "cumulative_log_intensity",
    "distributions",
    "integrate_log_intensity",
    "integrate_log_intensity_spatial",
    "integrate_log_intensity_spatiotemporal",
    "operators",
    "pad_events",
    "primitives",
    "time_varying_marks",
    "time_varying_retention",
]
