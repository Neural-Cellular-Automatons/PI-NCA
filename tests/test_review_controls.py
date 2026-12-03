"""Review controls: mean-projected residual, clip(+restore) wrappers, local flux limiter."""
import jax
import jax.numpy as jnp
import numpy as np

from pinca_jax.models import registry
from pinca_jax.models.review import limit_fluxes
from pinca_jax.physics import multichannel_divergence_update


def _perturbed(arch, C, bounds=None, seed=0):
    """Instantiate and randomise the zero-initialised head so the update is non-trivial."""
    model = registry.REGISTRY[arch].make(C, bounds=bounds)()
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    x = jax.random.uniform(k1, (3, 12, 12, C), minval=-0.95, maxval=0.95)
    params = model.init(k2, x)
    params = jax.tree_util.tree_map(
        lambda p: p + 0.3 * jax.random.normal(k2, p.shape), params)
    return model, params, x


def test_meanproj_conserves_each_field():
    for C in (1, 3):
        m, p, x = _perturbed("resid_meanproj", C)
        y = m.apply(p, x)
        assert not np.allclose(y, x)
        np.testing.assert_allclose(y.sum(axis=(1, 2)), x.sum(axis=(1, 2)), atol=1e-4)


def test_clip_and_cliprest_bounds_and_totals():
    b = (-1.0, 1.0)
    for base in ("plain_nca", "resnet_iso", "fno_small", "unet_iso"):
        m, p, x = _perturbed(base + "_clip", 1, bounds=b)
        y = m.apply(p, x)
        assert float(y.min()) >= b[0] - 1e-6 and float(y.max()) <= b[1] + 1e-6
        m, p, x = _perturbed(base + "_cliprest", 1, bounds=b)
        y = m.apply(p, x)
        assert float(y.min()) >= b[0] - 1e-6 and float(y.max()) <= b[1] + 1e-6
        np.testing.assert_allclose(y.sum(axis=(1, 2)), x.sum(axis=(1, 2)), atol=1e-3)


def test_limiter_bounded_and_conservative_for_any_flux():
    lo, hi = -1.0, 1.0
    key = jax.random.PRNGKey(3)
    for C in (1, 2):
        k1, k2, key = jax.random.split(key, 3)
        x = jax.random.uniform(k1, (4, 10, 10, C), minval=lo, maxval=hi)
        flux = 5.0 * jax.random.normal(k2, (4, 10, 10, 2 * C))   # wildly too large
        y = multichannel_divergence_update(x, limit_fluxes(x, flux, lo, hi))
        assert float(y.min()) >= lo - 1e-5 and float(y.max()) <= hi + 1e-5
        np.testing.assert_allclose(y.sum(axis=(1, 2)), x.sum(axis=(1, 2)), atol=1e-3)


def test_limiter_leaves_small_fluxes_untouched():
    x = jnp.zeros((1, 8, 8, 1))
    flux = 1e-3 * jax.random.normal(jax.random.PRNGKey(0), (1, 8, 8, 2))
    np.testing.assert_allclose(limit_fluxes(x, flux, -1.0, 1.0), flux, rtol=1e-6)


def test_limited_models_stay_in_bounds():
    for arch in ("pi_nca_lim", "ms_pi_nca_lim"):
        m, p, x = _perturbed(arch, 1, bounds=(-1.0, 1.0))
        y = x
        for _ in range(5):
            y = m.apply(p, y)
        assert float(y.min()) >= -1.0 - 1e-5 and float(y.max()) <= 1.0 + 1e-5
        np.testing.assert_allclose(y.sum(axis=(1, 2)), x.sum(axis=(1, 2)), atol=1e-3)
