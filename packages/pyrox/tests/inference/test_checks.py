"""`unsampled_params`: the parameters MCMC would leave at their start value."""

import numpyro
import numpyro.distributions as dist
from pyrox.inference import unsampled_params


def test_the_guide_does_not_count():
    def model():
        numpyro.sample("w", dist.Normal())

    def guide():
        loc = numpyro.param("w_loc", 0.0)
        numpyro.sample("w", dist.Delta(loc))

    assert unsampled_params(model) == ()
    assert unsampled_params(guide) == ("w_loc",)
