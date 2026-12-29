"""A mean function driven by a measured input through the kernel's own drift."""

from __future__ import annotations

import equinox as eqx
import gaussx_infer
from gaussx_infer import SDEKernel
from jaxtyping import Array, Float

from pyrox_ssm._markov import _increasing_times


class ForcedMean(eqx.Module):
    r"""The response of a kernel's drift to a known input, as a mean function.

    With $F$, $L$ and $H$ the drift, the noise input and the measurement row
    of the kernel,

    $$
    \mu(t) = H \, x(t), \qquad
    \frac{dx}{dt} = F x(t) + B \, u(t), \qquad x(t_1) = 0,
    \qquad f \sim \mathcal{GP}(\mu, k).
    $$

    The input $u$ is held from each of its times to the next, and its last
    value after the last time; the mean is zero up to the first one. The mean
    and the random part share one memory, so a slow current remembers the wind
    of last week with the lengthscale that its residuals have. Pass the same
    kernel to the prior and to the mean. The gain is a factor on ``forcing``.

    It maps ``(N,)`` times to ``(N,)`` values, the ``mean_fn`` of a prior over
    one record. A prior with several outputs needs one column for each:
    ``mean_fn=lambda t: mean(t)[:, None] * gains``. For padded sites under one
    forcing, wrap it as ``mean_fn=lambda t: mean(t)``. A
    `pyrox_ssm.WindowedMarkovGPPrior` averages the mean with 16 nodes per
    window, which is accurate for windows of a few input steps only.

    The kernel needs one drift matrix, so a `pyrox_ssm.ChangePointSDE` raises;
    pass the regime whose memory the input should follow.

    Cost $O((T + N) (d + U)^3)$ for $T$ input times, $N$ query times and $U$
    inputs (`gaussx_infer.sde_forced_response`).

    Attributes:
        sde_kernel: The kernel whose drift carries the input.
        forcing_times: Times of the input ``(T,)``, strictly increasing. Start
            them several memories before the first reading, since the response
            starts from zero.
        forcing: The input ``(T,)``, or ``(T, U)`` for $U$ inputs.
        input_matrix: $B$, shaped ``(d, U)``; ``None`` takes $L$, so that the
            input enters where the white noise does.

    Examples:
        A steady wind on a current with a memory of 2 days, which approaches
        $2 (1 - e^{-t/2})$:

        >>> import jax.numpy as jnp
        >>> import pyrox_ssm as pss
        >>> kernel = pss.MaternSDE(variance=1.0, lengthscale=2.0, order=0)
        >>> days = jnp.arange(4.0)
        >>> mean = pss.ForcedMean(kernel, days, jnp.ones(4))
        >>> [round(float(m), 2) for m in mean(jnp.array([0.0, 2.0, 40.0]))]
        [0.0, 1.26, 2.0]
        >>> prior = pss.MarkovGPPrior(kernel, days, mean_fn=mean)
    """

    sde_kernel: SDEKernel
    forcing_times: Float[Array, " T"]
    forcing: Float[Array, " T"] | Float[Array, "T U"]
    input_matrix: Float[Array, "d U"] | None = None

    def __check_init__(self) -> None:
        """Check that the input times increase.

        Raises:
            ValueError: If ``forcing_times`` is concrete and not 1-D or not
                strictly increasing.
        """
        _increasing_times(self.forcing_times)

    def __call__(self, times: Float[Array, " N"]) -> Float[Array, " N"]:
        """The mean at ``times``, in any order.

        Args:
            times: Query times ``(N,)``.

        Returns:
            The mean ``(N,)``.
        """
        states = gaussx_infer.sde_forced_response(
            self.sde_kernel,
            self.forcing_times,
            self.forcing,
            times,
            input_matrix=self.input_matrix,
        )
        return states @ self.sde_kernel.measurement_row()[0]
