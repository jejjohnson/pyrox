---
title: "13.5 · Space and time: a spatial GP with a trend"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.5 Space and time"
description: "In Spain the hottest day of the summer warms by 2.6 °C for each degree of the globe. We give each place its own level and its own trend, with a Gaussian process under both, and each summer a map of its own. Without the summers the trend looks three times surer than it is."
label: "xev-space-time"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gaussian process", "space-time", "trend", "climate change", "non-stationary", "spatial dependence", "heatwave", "extreme heat", "Spain", "AEMET", "NumPyro", "NUTS", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

Heat has a trend, and the trend is a map too. We give each place a level and a slope, put a Gaussian process under both, and fit 74 Spanish stations from 1961 to 2025 with NUTS. Then we find that the answer is far too sure, because a hot summer is hot at all stations at once. So each summer gets a map of its own: one Gaussian process in space and time. The mean trend hardly moves, from 2.8 to 2.6 °C for each degree of the globe. But its range was 2.7 to 2.9, and an honest one is 2.2 to 3.1.

+++

(xev-space-time-problem)=
## The problem

All maps of this chapter had one law for all years. For the wettest day that's defensible. For the hottest day it's wrong: in [7.1](#xev-warming) the hottest day of the year in Madrid moved up by 3.6 °C for each degree of the globe. So the map needs a clock.

Put a trend at each place, then, and a Gaussian process under the trends, as we did for the location. Four lines of code. But something breaks, and it breaks quietly. So far we've acted as if the years of two stations had nothing to do with each other. But a heatwave comes to half of Spain at once. If 40 stations report a hot summer, that's not 40 pieces of news.

You know this from sea level. Take the trend at 50 tide gauges on one coast. They all go up and down with the same large-scale wind and the same El Niño, so 50 gauges don't give you an error that's $\sqrt{50}$ times smaller. If you believe that they do, your trend looks sure, and a few windy years at the end of the record can make it.

**How fast does the hottest day warm at each place, and how sure can we be when all stations share the same summers?**

### Running example: The hottest day of the summer in Spain

The hottest day of June to September at 74 AEMET stations in mainland Spain and the Balearic Islands, no two closer than 25 km, each with at least 30 whole summers between 1961 and 2025. That's 4,006 summers. The clock is the warming of the globe, a mean over four years as in [7.1](#xev-warming): 0.23 °C above 1850 to 1900 in 1961, and 1.28 in 2025.

::::{figure}
:label: fig-xev-space-time-record

:::{anywidget} figures/space_time.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, a map of Spain with 74 stations, coloured by the trend of each one's own record. Neighbours often have quite different colours. Below, for the picked station, the hottest day of each month from June to September from 1961 to 2025 as grey dots, the hottest day of each summer in black, and an orange line that follows the globe upwards"
}
:::

Tap a station. The colours are the slopes of the orange lines.
::::

(xev-space-time-idea)=
## The idea

**ELI5: is the class getting better at maths?** Every month the kids write a test, and you want to know who's improving, and how fast. You draw a line through each kid's marks. But some tests were easy and some were hard, for *everybody*. If the last three tests were easy, all lines go up, and you'd swear that the whole class has improved. Thirty kids agree! They agree because they wrote the same tests. So you have to count the tests as well as the kids. With only a few tests you can't be so sure that the class got better, however many kids agree.

The tests are the summers. An easy test isn't equally easy for all, and a summer isn't equally hot everywhere: it can burn in the south and be cool in Galicia. So the push of a summer isn't a number. It's a map.

:::{prf:algorithm} A trend at every place
:label: xev-space-time-alg

**Input:** yearly maxima at many stations, and the warming of the globe.

1. Give each place a level and a slope, each with a field of its own ([Step 1](#xev-space-time-step-1)).
2. Give each summer a map of its own, drawn anew every year ([Step 2](#xev-space-time-step-2)).
3. Read the trend off the map, with its range ([Step 3](#xev-space-time-step-3)).

**Output:** the law at every place in every climate.
:::

(xev-space-time-model)=
## The model, piece by piece

(xev-space-time-step-1)=
### Step 1: A level and a slope for each place

:::{prf:assumption} A location that follows the globe
:label: xev-space-time-a1
:enumerator: A1

$$
\mu_t(s) = \alpha(s) + \beta(s)\, x_t + \delta_t(s)
$$

$$
\alpha \sim \mathcal{GP}(m_\alpha,\ k_\alpha), \quad \beta \sim \mathcal{GP}(\bar\beta,\ k_\beta)
$$

$x_t$ is the warming of the globe in year $t$, minus its mean over the years. The mean $m_\alpha$ of the level knows the height and the coast.
:::

$\beta(s)$ is the number we're after: °C of the hottest day for each degree of the globe. Its field has a mean $\bar\beta$, and each kernel has a smooth part and an own part for each place, as always in this chapter. The height and the coast are in the level because of [13.3](#xev-space-covariates). Here it's 7.2 °C less for each km up, and 7.3 °C less on the beach than far inland.

:::{prf:assumption} A GEV on top
:label: xev-space-time-a2
:enumerator: A2

$$
y_{jt} \sim \text{GEV}\!\left(\mu_t(s_j),\ \sigma(s_j),\ \xi\right)
$$

$\log \sigma$ has a field too. $\xi$ is one number for all of Spain. Neither moves with the years.
:::

(xev-space-time-step-2)=
### Step 2: A map for each summer

Uses [Step 1](#xev-space-time-step-1).

:::{prf:assumption} Summers are maps, drawn anew each year
:label: xev-space-time-a3
:enumerator: A3

$$
\delta_t \sim \mathcal{GP}(0,\ k_\delta)
$$

and the maps of two years have nothing to do with each other.
:::

$\delta_t(s)$ is how much hotter the summer of year $t$ was at $s$ than its climate. All of it together is one Gaussian process in space *and* time, and its kernel says what two summers at two places have in common:

$$
\begin{aligned}
k\big((s,t),(s',t')\big) ={} & k_\alpha(s, s') \\
& + x_t\, x_{t'}\, k_\beta(s, s') \\
& + [t = t']\; k_\delta(s, s')
\end{aligned}
$$ (xev-space-time-eq-kernel)

Here $[t = t']$ is 1 within the same summer and 0 otherwise. Read it line by line. Two places share a level in all years. They share a slope, and that matters more the further the climate is from its mean. And they share the weather, but only within the same summer.

Here are the 65 maps that the model finds:

::::{figure}
:label: fig-xev-space-time-summers

:::{anywidget} figures/space_time.mjs
:css: figures/start.css

{
  "figure": "summers",
  "alt": "A map of the summer of 2003: up to 3 °C hotter than its climate in Galicia, nearly as much in western Andalusia, and near zero in Albacete. Below, a bar for each summer from 1961 to 2025 with its mean over the stations: 1977 is lowest with minus 2.7 °C, 2022 is highest with plus 1.6"
}
:::

Move through the summers.
::::

A typical push is 1.2 °C strong (1.2 to 1.3), and at 330 km (280 to 370) about half of it is left. So a hot summer is neither a dot nor all of Spain. Take 2003, the one everybody in Europe remembers. It pushed the hottest day up by 3 °C in Galicia, by nearly as much in western Andalusia, and not at all in Albacete. The strangest summer on the list is 1977. It was 2.7 °C cooler than its climate, over all stations.

Do you see that the bars don't climb? They shouldn't. The climate is in $\alpha$ and $\beta$, and what's left for the pushes is weather.

:::{dropdown} Code: 14 stations, with and without shared summers

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_gp import GPPrior, gp_sample
from pyrox_xtreme.primitives import gev_log_prob

jax.config.update("jax_enable_x64", True)

# the warming of the globe since 1850 to 1900, °C, 1961 to 2025, a mean over four years (NOAAGlobalTemp 6.1)
WARMING = """
0.23 0.22 0.22 0.17 0.13 0.11 0.10 0.13 0.18 0.19 0.17 0.20 0.22 0.20 0.22 0.19 0.20 0.24 0.29 0.37 0.41 0.42 0.45
0.42 0.37 0.39 0.39 0.44 0.47 0.52 0.54 0.50 0.50 0.48 0.49 0.52 0.57 0.65 0.63 0.65 0.66 0.66 0.71 0.74 0.77 0.78
0.79 0.79 0.78 0.80 0.80 0.82 0.83 0.83 0.90 0.99 1.06 1.09 1.12 1.12 1.11 1.11 1.16 1.22 1.28
"""
# 14 stations: latitude, longitude, and the hottest day of each summer in tenths of a degree, "." if a month is missing. Source: AEMET
STATIONS = """
43.36 -1.79 364 380 380 346 338 332 350 390 348 378 341 338 332 376 396 370 300 312 306 364 344 396 356 374 380 352
328 350 360 342 400 368 330 358 404 376 326 388 341 365 350 335 398 356 349 370 378 358 376 364 362 375 392 368 387
380 386 345 398 422 333 427 371 407 397 /
42.89 -8.41 360 350 332 346 330 340 335 348 348 345 326 330 334 315 322 335 318 340 344 326 360 326 330 332 350 336
360 356 348 394 334 340 374 330 376 345 322 370 352 355 372 338 390 335 350 381 328 335 319 345 355 350 385 351 378
390 362 362 321 357 341 385 366 330 345 /
42.59 -5.65 340 343 329 350 335 343 337 364 348 332 330 323 330 330 340 350 318 338 340 356 360 352 336 336 342 344
382 374 352 358 348 344 348 334 364 332 328 358 334 334 338 334 354 346 340 362 336 340 326 340 338 354 340 328 344
340 354 353 357 351 355 382 375 361 362 /
42.36 -3.62 338 340 330 350 350 354 332 352 340 338 328 320 340 360 356 356 318 348 348 354 378 378 338 336 346 345
380 368 364 357 368 356 362 352 374 350 329 373 356 364 366 364 388 362 370 365 368 357 350 345 367 372 342 346 359
356 368 367 388 382 380 393 390 376 385 /
40.96 -5.50 345 360 350 360 370 380 365 380 365 342 336 334 356 354 350 356 326 355 350 351 366 355 340 360 360 360
382 372 372 372 373 368 382 356 394 352 348 370 370 364 360 352 380 375 388 366 390 369 368 376 373 410 374 376 384
390 380 391 394 397 402 409 411 395 395 /
38.37 -0.49 412 394 364 376 378 368 398 374 392 374 388 326 332 350 374 344 328 364 354 366 322 352 342 382 348 376
358 398 376 366 364 346 366 414 356 356 352 356 382 364 368 348 354 360 367 348 341 364 382 404 376 384 369 380 382
388 354 364 366 347 395 420 360 364 399 /
39.48 -0.37 358 410 360 370 354 395 364 366 375 366 367 316 348 400 342 356 376 352 326 374 326 372 356 356 386 418
360 378 348 370 367 362 372 425 360 378 362 382 384 403 390 350 384 388 375 331 390 385 395 430 371 382 365 416 378
351 370 372 414 346 396 380 445 348 387 /
38.95 -1.86 375 380 364 368 385 390 400 380 375 380 382 356 402 376 408 400 372 426 402 394 386 410 386 400 382 382
384 380 380 366 390 374 370 404 394 391 360 392 406 385 396 375 388 395 406 384 388 374 400 382 376 420 370 376 405
390 408 407 387 404 433 410 429 413 412 /
38.88 -6.81 407 417 392 400 418 430 412 430 396 400 380 390 406 418 406 410 384 424 412 418 434 406 404 396 414 400
404 430 418 418 428 416 418 406 444 398 390 412 430 406 404 402 448 426 434 417 419 404 408 419 420 433 410 392 415
437 454 447 402 419 435 443 429 433 435 /
40.47 -3.56 366 380 384 368 392 406 398 387 390 384 386 368 382 390 396 398 360 402 388 388 398 392 371 398 388 394
406 402 412 399 412 398 410 398 422 386 385 392 379 380 380 373 398 396 407 400 399 393 393 377 390 409 388 385 405
395 411 405 412 412 427 422 408 411 412 /
38.88 1.38 318 340 330 330 344 356 346 350 350 346 342 324 326 322 342 334 300 322 330 326 338 364 364 334 340 358 352
364 366 346 346 340 348 362 354 350 340 344 340 366 333 333 365 345 341 338 313 336 349 364 341 352 348 336 354 384
364 370 344 349 350 410 360 335 347 /
41.11 -1.41 342 370 354 356 366 376 382 376 366 368 356 330 370 378 372 370 348 384 376 378 392 392 394 376 372 370
402 376 378 366 390 366 384 390 397 373 353 378 388 380 385 380 386 377 385 376 390 390 388 381 399 410 386 375 394
386 390 375 407 395 406 396 407 388 398 /
36.75 -6.06 382 426 378 404 398 390 440 410 376 404 396 372 416 408 430 410 378 424 416 410 420 444 390 400 424 394
398 410 414 404 424 408 412 413 447 420 394 406 409 414 399 395 451 429 404 426 417 . 410 419 403 439 418 419 415 446
435 422 402 423 443 445 441 432 458 /
40.07 -2.13 340 359 346 350 366 386 388 358 356 360 . 344 366 364 374 368 336 378 366 384 396 374 370 366 360 358 388
370 360 368 374 365 389 380 392 370 352 361 365 360 360 360 380 372 372 370 384 368 379 366 367 397 361 359 384 382
390 386 392 385 415 409 404 391 396
"""
z = np.array(WARMING.split(), float)
z = z - z.mean()
rows = [r.split() for r in STATIONS.split("/")]
lat, lon = np.array([r[:2] for r in rows], float).T
y = np.array([[np.nan if v == "." else float(v) / 10 for v in r[2:]] for r in rows])  # (station, summer), °C
seen = np.isfinite(y)
a, b = np.radians(lat), np.radians(lon)
X = jnp.asarray(6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1))  # km


def heat(together):
    level = numpyro.sample("level", dist.Normal(38, 10).expand([len(X)]).to_event(1))
    pace = numpyro.sample("pace", dist.Normal(0, 3))  # °C per °C of the globe, the mean over the map
    size, own = numpyro.sample("size", dist.HalfNormal(1.0)), numpyro.sample("own", dist.HalfNormal(0.5))
    length = numpyro.sample("length", dist.LogNormal(5.0, 0.8))  # km
    kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.White(own**2)
    slope = pace + gp_sample("slope", GPPrior(kernel, X), whitened=True)
    scale = numpyro.sample("scale", dist.LogNormal(0.6, 0.5).expand([len(X)]).to_event(1))
    shape = numpyro.sample("shape", dist.Normal(0, 0.2))
    loc = level[:, None] + slope[:, None] * z
    if together:  # each summer has a map of its own
        strong = numpyro.sample("strong", dist.HalfNormal(2.0))  # °C
        far = numpyro.sample("far", dist.LogNormal(5.0, 0.8))  # km
        K = kl.Matern(nu=1.5, lengthscale=far, variance=1.0)(X, X) + 1e-6 * jnp.eye(len(X))
        raw = numpyro.sample("raw", dist.Normal(0, 1).expand(y.shape).to_event(2))
        loc = loc + strong * jnp.linalg.cholesky(K) @ raw
    each = gev_log_prob(jnp.where(seen, y, loc), loc, scale[:, None], shape)
    numpyro.factor("summers", jnp.where(seen, each, 0.0).sum())
    numpyro.deterministic("mean_slope", slope.mean())


start = dict(level=jnp.nanmean(y, 1), scale=jnp.nanstd(y, 1), shape=jnp.array(-0.1), raw=jnp.zeros(y.shape), strong=jnp.array(0.5))
for together in (False, True):
    kernel = NUTS(heat, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=400, num_samples=400, num_chains=2, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), together)
    draws = run.get_samples()
    low, middle, high = np.quantile(draws["mean_slope"], [0.05, 0.5, 0.95])
    print("summers that are maps" if together else "no push")
    print(f"  the mean slope: {middle:.1f} °C for each degree of the globe ({low:.1f} to {high:.1f})")
    if together:
        low, middle, high = np.quantile(draws["far"], [0.05, 0.5, 0.95])
        print(f"  a hot summer is {np.median(draws['strong']):.1f} °C strong and reaches {middle:.0f} km ({low:.0f} to {high:.0f})")
```

The mean slope is about the same, 2.6 and 2.5, but its range is twice as wide when the summers are shared: 1.9 to 3.0 instead of 2.3 to 2.9. To keep it short, the listing has no height, no coast and no fields for the level and the scale. It runs in about a minute.
:::

(xev-space-time-step-3)=
### Step 3: Read the trend

Uses [Step 2](#xev-space-time-step-2).

The table has two fits of the same 74 records. The only difference is [A3](#xev-space-time-a3).

| | No push | Summers are maps |
|---|---|---|
| mean slope of the stations, °C per °C | 2.8 (**2.7 to 2.9**) | 2.6 (**2.2 to 3.1**) |
| spread of the slopes over the stations | 0.7 (0.6 to 0.9) | 0.8 (0.7 to 1.0) |
| shape $\xi$ | −0.20 (−0.21 to −0.18) | −0.12 (−0.15 to −0.10) |

The mean hardly moves. Its range gets more than three times wider. **74 stations and 65 summers aren't 4,006 independent numbers. For the trend of all of Spain they're worth about 400.** 

The shape moves too. Without a push, the GEV has to hold the weather of the summers as well. That makes its scale larger, 1.9 °C instead of 1.3, and its shape more negative, because the pushes have the short tails of a normal law. (The first fit had 37 failed steps out of 2,000, the second none.)

And the map of the slopes?

::::{figure}
:label: fig-xev-space-time-trends

:::{anywidget} figures/space_time.mjs
:css: figures/start.css

{
  "figure": "trends",
  "alt": "A map of Spain with a dot for each station, coloured by its own trend: from minus 0.1 °C for each degree of the globe in Cádiz to 6.3 in Girona, with strong and weak ones side by side. Buttons show the trend as a map instead, which is nearly one colour, from 2.4 to 3.2, and the width of its range"
}
:::

Compare the stations alone with the map.
::::

Cádiz by itself cools a little, −0.1 °C for each degree of the globe. Jerez, 33 km away, warms by 3.1. Girona has 6.3. If you colour a map with these numbers, you'll find a story for each blot.

The model doesn't fall for it. For it, probably most of the differences are of the kind that a neighbour doesn't share: the own part of a slope has a spread of 0.7 (0.5 to 0.9), the smooth part one of 0.5 (0.1 to 1.1). It can't know why. A station that moved, a town that grew around it, the sea breeze in Cádiz that Jerez doesn't get, or luck: all of that ends up in the own part. What's left for the map goes from 2.4 to 3.2, highest in Catalonia, and the range at each place is 1.3 to 2.2 wide. So the difference between the two ends of the map is smaller than what we don't know at either end.

Is that a failure? No. It's an answer: **the warming is clear, its map isn't.** Over all of Iberia the mean slope is 2.7 (2.2 to 3.1), and nothing near zero is left. More than twice as fast as the globe. Land warms faster than the ocean, and the globe is mostly ocean. And a dry summer soil can't cool itself by evaporation ([7.1](#xev-warming)).

And with a level and a slope at each place, the map can be asked about any climate:

::::{figure}
:label: fig-xev-space-time-warmer

:::{anywidget} figures/space_time.mjs
:css: figures/start.css

{
  "figure": "warmer",
  "alt": "A map of the location of the hottest day in Iberia for a globe that is 0.3 °C warmer than in 1850 to 1900: from 25 °C in the high mountains to 42 °C in the Guadalquivir valley. A slider moves the globe from 0.2 to 2 °C, and the whole map turns redder"
}
:::

Move the globe from the 1960s to today, and further.
::::

In the climate of the 1960s, with the globe 0.2 °C above 1850 to 1900, the location was above 40 °C on 6 % of the land. Today, at 1.28, it's 36 %. (The land is all of Iberia. There are no stations in Portugal, so there the map only guesses.) At 2 °C it would be 60 %, *if* the line goes on being a line. No summer in the data has seen such a globe, so nothing here has checked that. ([8.2](#xev-splines) shows how badly a curve can behave after its last year. A line is just better at hiding it.)

This is the location in a summer without a push. A real one adds a push of 1.2 °C, up or down, and then the luck of the GEV.

(xev-space-time-test)=
## Does it hold?

We hide all summers from 2006 on, fit the others, and ask about the 20 that are left. The warming of the globe in these years is given, their weather isn't.

| | Nats per summer at a station | Years above the 1-in-10 height | Years above the 1-in-100 height | Mean over all stations inside its 90 % range |
|---|---|---|---|---|
| no trend, summers are maps | −2.41 | 33 % | 8.1 % | 9 of 20 |
| one slope for all, summers are maps | −1.97 | 12 % | 1.4 % | 18 of 20 |
| a map of slopes, summers are maps | −1.97 | 11 % | 1.4 % | **19 of 20** |
| a map of slopes, no push | **−1.94** | 9 % | 0.5 % | 8 of 20 |

Three things in this table surprised me at least a bit.

First, **you need the trend**. A law that stands still told us 1.5 °C too little for the 20 summers. A third of the years passed their "10-year height".

Second, **you don't need the map of the trend**. One slope for all of Spain is as good. That agrees with Step 3: when the map hardly knows its own colours, it can't help much either. The own parts of the slopes don't help here, too: with 45 summers, a station's own slope is hardly known.

And third, look at the last row. Asked about one station at a time, the model without a push does as well as the others. The gaps are a few hundredths of a nat, and only 20 summers decide them. So for one place the pushes hardly matter. But ask about all stations together, and it fails badly:

::::{figure}
:label: fig-xev-space-time-ahead

:::{anywidget} figures/space_time.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "The mean of the hottest day over the stations for each summer from 2006 to 2025, with the 90 percent range told by the fit to 2005. Without a push the band is about 0.8 °C wide and 12 of the 20 dots are outside. With summers that are maps the band is 3 °C wide and 19 dots are inside"
}
:::

Press *Summers that are maps*.
::::

It believes that 74 independent dice give a very steady mean. The weather has far fewer dice. Whoever pays for the hospitals or the power grid of a whole country needs the second band, not the first.

(xev-space-time-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-space-time-a1), a straight line in the globe | the soil dries out and the hottest days run ahead | the last years are all above the line | a [bend](#xev-splines), or a [curve in time](#xev-gp-trend) for each place |
| [A1](#xev-space-time-a1), a station is the same station for 65 years | it moved from the town to the airport | a slope that no neighbour has | split the record at the move, or a step in the level |
| [A2](#xev-space-time-a2), a scale that stands still | summers get more variable | too many years pass both ends | a [slope in the scale](#xev-all-moving), one for all places |
| [A3](#xev-space-time-a3), summers have nothing to do with each other | a slow ocean that stays warm for years | pushes with the same sign in a row | a state that [remembers](#xev-region) |
| [A3](#xev-space-time-a3), a push moves the whole law | heat of one or two days | neighbours that still agree in what's left over | chapter 14 |

(xev-space-time-which)=
## Which one to use

| You want | Take |
|---|---|
| the trend at one station | its slope in this model. Its own line ([8.1](#xev-linear-trend)) if that's all you have |
| the mean trend of a region | a push for each year, always. The rest is decoration |
| a map of trends | a field for the slope, and look at how large it is before you colour it |
| a level map for today | a level and a slope for each place, at today's warming |
| rain | first check that your data don't [drift](#xev-intensity) |

If you remember one thing: **stations that share the weather aren't independent witnesses.** Give each year its own map, and see what's left.

One thing is still slow here: NUTS took 10 minutes for 74 stations. What do we do with 700? That's [13.6](#xev-many-places).

(xev-space-time-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $s_j$ | a place, and that of station $j$ | $\mathbb{R}^3$ | km |
| $y_{jt}$ | hottest day of the summer of year $t$ at station $j$ | $\mathbb{R}$ | °C |
| $x_t$ | warming of the globe, minus its mean over the years | $\mathbb{R}$ | °C |
| $\alpha(s)$ | level: the location in the mean climate | $\mathbb{R}$ | °C |
| $\beta(s)$, $\bar\beta$ | slope of a place, and the mean of its field | $\mathbb{R}$ | °C per °C |
| $\delta_t(s)$ | push of a summer | $\mathbb{R}$ | °C |
| $\mu_t$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $m_\alpha(s)$ | mean of the level: height and coast | $\mathbb{R}$ | °C |
| $k$ | kernel of the location in space and time | $\mathbb{R}$ | °C² |
| $k_\alpha$, $k_\beta$, $k_\delta$ | kernels of the level, the slope and the pushes | $\mathbb{R}$ | °C², —, °C² |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Sources: the records are from AEMET, the warming of the globe is NOAAGlobalTemp 6.1, the heights are from the Terrain Tiles on AWS, and the coast is Natural Earth's.
