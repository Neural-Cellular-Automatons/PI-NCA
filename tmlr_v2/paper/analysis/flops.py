"""Analytic per-step cost for one field at 48^2, from the layer shapes in the model code.

conv(k, cin, cout, frac): k*k*cin*cout multiply-accumulates (MACs) per output cell, times the
fraction of cells the layer runs on (U-Net levels run at 1/4 and 1/16 of the cells).
Fourier layer (width w, modes m, two retained corners): pointwise w*w MACs per cell, spectral
mixing 2*m*m*w*w complex MACs per sample (4 real MACs each), and one forward plus one inverse
real FFT per channel at 2.5 N log2 N flops each. FLOPs = 2*MACs + FFT flops.
Parameter totals are recomputed from the same shapes as a check against the trained models.
Usage: python -I flops.py  -> flops.json
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
N = 48 * 48; L = math.log2(N)


def conv(k, ci, co, frac=1.0, bias=True):
    return dict(mac=k * k * ci * co * frac, par=k * k * ci * co + (co if bias else 0), fft=0.0)


def fourier(w, m):
    mac_spec = 4 * 2 * m * m * w * w / N
    return [dict(mac=mac_spec, par=2 * 2 * m * m * w * w, fft=2 * 2.5 * L * w), conv(1, w, w)]


A = {
    "pi_nca": [conv(3, 1, 32), conv(1, 32, 64), conv(1, 64, 32), conv(1, 32, 2, bias=False)],
    "mc_flux_nca": [conv(3, 1, 48), conv(1, 48, 96), conv(1, 96, 48), conv(1, 48, 2, bias=False)],
    "multiscale_flux_nca": [conv(3, 1, 24)] * 3 + [conv(1, 72, 64), conv(1, 64, 2, bias=False)],
    "spectral_flux_nca": [conv(3, 1, 32), conv(1, 32, 64), conv(1, 64, 2, bias=False), conv(1, 1, 16)]
                         + fourier(16, 8) + fourier(16, 8) + [conv(1, 16, 1)],
    "plain_nca": [conv(3, 1, 48), conv(1, 48, 64), conv(1, 64, 48), conv(1, 48, 1, bias=False)],
    "resnet_iso": [conv(3, 1, 12)] + [conv(3, 12, 12)] * 4 + [conv(1, 12, 1, bias=False)],
    "resnet": [conv(3, 1, 32)] + [conv(3, 32, 32)] * 8 + [conv(1, 32, 1, bias=False)],
    "unet_iso": [conv(3, 1, 4), conv(3, 4, 4), conv(3, 4, 8, .25), conv(3, 8, 8, .25), conv(3, 8, 16, 1 / 16),
                 conv(3, 16, 16, 1 / 16), conv(3, 24, 8, .25), conv(3, 8, 8, .25), conv(3, 12, 4), conv(3, 4, 4),
                 conv(1, 4, 1, bias=False)],
    "unet": [conv(3, 1, 24), conv(3, 24, 24), conv(3, 24, 48, .25), conv(3, 48, 48, .25), conv(3, 48, 96, 1 / 16),
             conv(3, 96, 96, 1 / 16), conv(3, 144, 48, .25), conv(3, 48, 48, .25), conv(3, 72, 24), conv(3, 24, 24),
             conv(1, 24, 1, bias=False)],
    "fno_small": [conv(1, 1, 8)] + fourier(8, 4) * 2 + [conv(1, 8, 8), conv(1, 8, 1)],
    "fno": [conv(1, 1, 24)] + fourier(24, 8) * 4 + [conv(1, 24, 24), conv(1, 24, 1)],
}
out = {}
for a, layers in A.items():
    mac = sum(l["mac"] for l in layers); fft = sum(l["fft"] for l in layers); par = sum(l["par"] for l in layers)
    out[a] = dict(params_est=par, macs_per_cell=mac, flops_per_cell=2 * mac + fft)
    print(f"{a:22s} params~{par:8.0f} MAC/cell={mac:8.0f} FLOP/cell={2*mac+fft:8.0f}")
json.dump(out, open(os.path.join(HERE, "flops.json"), "w"), indent=1)
