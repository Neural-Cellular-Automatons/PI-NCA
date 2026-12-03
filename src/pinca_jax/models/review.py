"""Controls requested in review: how conservation and bounds are imposed.

* `MeanProjResidualNCA`  - PI-NCA trunk, unconstrained residual head, then each field's
  increment is shifted to zero mean. Conserves every field's total exactly, like the flux
  head, but by projection after the fact rather than by the structure of the update.
* `ClipRestore`          - wraps any unconstrained emulator: clip its output to the
  physical range, and optionally restore each field's total with the same
  capacity-proportional restoration the bounded flux models use. Gives the unconstrained
  baselines the same bound handling the bounded flux models get.
* `LimitedFluxNCA`       - PI-NCA trunk (or the multi-scale trunk) whose face fluxes are
  scaled by a local, Zalesak-style limiter so that no cell leaves [lo, hi]. Bounded and
  conservative with no global step: a local alternative to clip + global restoration.
"""
from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp

from ..physics import (conserve_energy_bounded, conserve_energy_per_channel,
                       multichannel_divergence_update, total_mass_per_channel)

_HE = nn.initializers.he_normal()


def _trunk(x, pf, hf, name_prefix=""):
    p = nn.Conv(pf, (3, 3), padding="CIRCULAR", kernel_init=_HE, name=name_prefix + "perceive")(x)
    h = nn.relu(p)
    h = nn.relu(nn.Conv(hf, (1, 1), kernel_init=_HE, name=name_prefix + "proc1")(h))
    return nn.relu(nn.Conv(pf, (1, 1), kernel_init=_HE, name=name_prefix + "proc2")(h))


class MeanProjResidualNCA(nn.Module):
    """Same trunk and parameter count as PI-NCA's residual twin; per-field mean projection."""
    out_channels: int = 1
    perceive_features: int = 32
    hidden_features: int = 64

    @nn.compact
    def __call__(self, x):
        tgt = total_mass_per_channel(x)
        h = _trunk(x, self.perceive_features, self.hidden_features)
        delta = nn.Conv(self.out_channels, (1, 1), use_bias=False,
                        kernel_init=nn.initializers.zeros, name="update")(h)
        return conserve_energy_per_channel(x + delta, tgt)


class ClipRestore(nn.Module):
    """Clip any emulator's output to [lo, hi]; with `restore`, put each field's total back."""
    base: nn.Module
    bounds: tuple = (-1.0, 1.0)
    restore: bool = False

    @nn.compact
    def __call__(self, x):
        lo, hi = self.bounds
        out = jnp.clip(self.base(x), lo, hi)
        if self.restore:
            out = conserve_energy_bounded(out, total_mass_per_channel(x), lo, hi)
        return out


def limit_fluxes(x, flux, lo, hi, eps=1e-12):
    """Scale face fluxes so the divergence update keeps every cell in [lo, hi].

    Layout as in `multichannel_divergence_update`: fx[i] moves mass from cell i to its +x
    neighbour, fy[i] to its +y neighbour. Each cell may lose at most (s - lo) and gain at
    most (hi - s); a face flux is scaled by the tighter of its donor's outflow factor and
    its receiver's inflow factor. Fluxes stay antisymmetric, so totals are unchanged, and
    a state that starts inside [lo, hi] stays inside it.
    """
    B, H, W, C = x.shape
    f = flux.reshape(B, H, W, C, 2)
    fx, fy = f[..., 0], f[..., 1]
    pos, neg = jax.nn.relu, lambda v: jax.nn.relu(-v)
    fx_in, fy_in = jnp.roll(fx, 1, axis=2), jnp.roll(fy, 1, axis=1)   # faces on the - side
    out_ = pos(fx) + pos(fy) + neg(fx_in) + neg(fy_in)
    in_ = neg(fx) + neg(fy) + pos(fx_in) + pos(fy_in)
    r_out = jnp.minimum(1.0, jax.nn.relu(x - lo) / (out_ + eps))
    r_in = jnp.minimum(1.0, jax.nn.relu(hi - x) / (in_ + eps))
    # receiver of fx[i] is i+e_x (roll by -1 brings its factor to index i)
    rx_out_n, rx_in_n = jnp.roll(r_out, -1, axis=2), jnp.roll(r_in, -1, axis=2)
    ry_out_n, ry_in_n = jnp.roll(r_out, -1, axis=1), jnp.roll(r_in, -1, axis=1)
    cx = jnp.where(fx >= 0, jnp.minimum(r_out, rx_in_n), jnp.minimum(r_in, rx_out_n))
    cy = jnp.where(fy >= 0, jnp.minimum(r_out, ry_in_n), jnp.minimum(r_in, ry_out_n))
    return jnp.stack([cx * fx, cy * fy], axis=-1).reshape(B, H, W, 2 * C)


class LimitedFluxNCA(nn.Module):
    """PI-NCA (or, with `dilations`, the multi-scale trunk) with a local flux limiter."""
    out_channels: int = 1
    bounds: tuple = (-1.0, 1.0)
    perceive_features: int = 32
    hidden_features: int = 64
    dilations: tuple | None = None

    @nn.compact
    def __call__(self, x):
        lo, hi = self.bounds
        x = jnp.clip(x, lo, hi)            # inputs are in range; guards float overshoot only
        if self.dilations is None:
            h = _trunk(x, self.perceive_features, self.hidden_features)
        else:
            h = _multiscale_trunk(x, self.dilations)
        flux = nn.Conv(2 * self.out_channels, (1, 1), use_bias=False,
                       kernel_init=nn.initializers.zeros, name="flux_head")(h)
        return multichannel_divergence_update(x, limit_fluxes(x, flux, lo, hi))


def _multiscale_trunk(x, dilations, features=24, hidden=64):
    """The MultiScaleFluxNCA trunk (dilated 3x3 perceptions, concat, one hidden layer).
    Called inside LimitedFluxNCA's compact scope, so the layer names match that model's."""
    percepts = [nn.Conv(features, (3, 3), padding="CIRCULAR", kernel_dilation=(d, d),
                        kernel_init=_HE, name=f"perceive_d{d}")(x) for d in dilations]
    h = nn.relu(jnp.concatenate(percepts, axis=-1))
    return nn.relu(nn.Conv(hidden, (1, 1), kernel_init=_HE, name="proc1")(h))
