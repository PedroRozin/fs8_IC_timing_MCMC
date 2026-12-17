# -*- coding: utf-8 -*-
"""
like_bao.py
===========

Likelihood de BAO y horizonte de sonido en la época de arrastre r_d calculado con CLASS.

Datos: tabla de Leizerovich et al. 2022 (arXiv:2112.01492, Tabla III; los mismos archivos que
fR-MCMC/fr_mcmc/source/BAO): D_V/r_d, D_A/r_d, D_M/r_d, D_H/r_d y H r_d. Como en ese trabajo, covarianza
diagonal con sigma^2 = sigma_stat^2 + sigma_sys^2. Distancias según distances.py (definiciones del mismo paper).

r_d (CLASS):
  * r_d solo depende de la física pre-recombinación, donde Hu-Sawicki es indistinguible de LCDM, así que
    se calcula con CLASS en LCDM con los mismos omega_b = Omega_b h^2 y omega_cdm = Omega_m h^2 - omega_b
    (N_eff y T_CMB por defecto de CLASS, Y_He de BBN). A omega_b y omega_cdm fijos r_d no depende de h
    (verificado: < 1e-7).
  * Para no llamar a CLASS en cada paso (~30 ms), se calcula una vez una grilla (omega_b, omega_cdm) con
    CLASS ('rs_d') y se interpola con un spline bicúbico de log r_d. La grilla se guarda en data/cache/.
    Error de interpolación verificado contra CLASS directo en rd_check().
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distances as D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO / 'data' / 'cache'

# z_eff, valor, sigma_stat, sigma_sys, observable, referencia
BAO_TABLE = [
    (0.15,  4.473,     0.159,   0.0,     'DV/rd', 'Ross et al. 2015 (SDSS DR7 MGS)'),
    (0.44,  11.548,    0.559,   0.0,     'DV/rd', 'Kazin et al. 2014 (WiggleZ)'),
    (0.60,  14.946,    0.680,   0.0,     'DV/rd', 'Kazin et al. 2014 (WiggleZ)'),
    (0.73,  16.931,    0.579,   0.0,     'DV/rd', 'Kazin et al. 2014 (WiggleZ)'),
    (1.52,  26.005,    0.995,   0.0,     'DV/rd', 'Ata et al. 2018 (eBOSS quasars)'),
    (0.81,  10.75,     0.43,    0.0,     'DA/rd', 'Abbott et al. 2019 (DES Y1)'),
    (0.38,  10.272,    0.135,   0.074,   'DM/rd', 'Alam et al. 2017 (BOSS DR12)'),
    (0.51,  13.378,    0.156,   0.095,   'DM/rd', 'Alam et al. 2017 (BOSS DR12)'),
    (0.61,  15.449,    0.189,   0.108,   'DM/rd', 'Alam et al. 2017 (BOSS DR12)'),
    (0.698, 17.65,     0.30,    0.0,     'DM/rd', 'Bautista et al. 2021 (eBOSS LRG)'),
    (1.48,  30.21,     0.79,    0.0,     'DM/rd', 'Neveux et al. 2020 (eBOSS QSO)'),
    (2.33,  37.77,     2.13,    0.0,     'DM/rd', 'Bautista et al. 2017 (BOSS Lya)'),
    (2.40,  36.6,      1.2,     0.0,     'DM/rd', 'du Mas des Bourboux et al. 2017 (Lya x QSO)'),
    (0.698, 19.77,     0.47,    0.0,     'DH/rd', 'Bautista et al. 2021 (eBOSS LRG)'),
    (1.48,  13.23,     0.47,    0.0,     'DH/rd', 'Neveux et al. 2020 (eBOSS QSO)'),
    (2.33,  9.07,      0.31,    0.0,     'DH/rd', 'Bautista et al. 2017 (BOSS Lya)'),
    (2.40,  8.94,      0.22,    0.0,     'DH/rd', 'du Mas des Bourboux et al. 2017 (Lya x QSO)'),
    (0.38,  12044.07,  251.226, 133.002, 'H*rd',  'Alam et al. 2017 (BOSS DR12) [km/s]'),
    (0.51,  13374.09,  251.226, 147.78,  'H*rd',  'Alam et al. 2017 (BOSS DR12) [km/s]'),
    (0.61,  14378.994, 266.004, 162.558, 'H*rd',  'Alam et al. 2017 (BOSS DR12) [km/s]'),
]
Z_BAO = np.array([r[0] for r in BAO_TABLE])
VAL_BAO = np.array([r[1] for r in BAO_TABLE])
ERR_BAO = np.sqrt(np.array([r[2] for r in BAO_TABLE])**2 + np.array([r[3] for r in BAO_TABLE])**2)
KIND_BAO = [r[4] for r in BAO_TABLE]
N_BAO = len(Z_BAO)

# ----------------------------------------------------------------------------------------------------
# r_d con CLASS: grilla e interpolación
# ----------------------------------------------------------------------------------------------------
WB_GRID = np.linspace(0.015, 0.030, 31)
WC_GRID = np.geomspace(0.005, 1.0, 61)
RD_CACHE = CACHE_DIR / f'rd_class_wb{WB_GRID[0]:g}-{WB_GRID[-1]:g}x{WB_GRID.size}_wc{WC_GRID[0]:g}-{WC_GRID[-1]:g}x{WC_GRID.size}.npz'


def rd_class(omega_b, omega_cdm, h=0.68):
    """r_d [Mpc] directo de CLASS (derivado 'rs_d'), LCDM con los mismos omega_b y omega_cdm."""
    from classy import Class
    cl = Class()
    cl.set({'h': h, 'omega_b': omega_b, 'omega_cdm': omega_cdm})
    try:
        cl.compute(['thermodynamics'])
        return float(cl.get_current_derived_parameters(['rs_d'])['rs_d'])
    finally:
        cl.struct_cleanup()
        cl.empty()


def _rd_row(wb):
    return [rd_class(wb, wc) for wc in WC_GRID]


def build_rd_grid(ncores=8):
    from multiprocessing import get_context
    t0 = time.time()
    with get_context('fork').Pool(ncores) as pool:
        rd = np.array(pool.map(_rd_row, WB_GRID))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(RD_CACHE, wb=WB_GRID, wc=WC_GRID, rd=rd)
    print(f'Grilla de r_d con CLASS: {rd.size} puntos en {time.time() - t0:.1f} s -> {RD_CACHE}')


_SPL = None


def _spline():
    global _SPL
    if _SPL is None:
        if not RD_CACHE.exists():
            build_rd_grid()
        g = np.load(RD_CACHE)
        _SPL = RectBivariateSpline(g['wb'], np.log(g['wc']), np.log(g['rd']), kx=3, ky=3)
    return _SPL


def rd_interp(omega_b, omega_cdm):
    """r_d [Mpc] interpolado de la grilla de CLASS (devuelve nan fuera de la grilla)."""
    if not (WB_GRID[0] <= omega_b <= WB_GRID[-1] and WC_GRID[0] <= omega_cdm <= WC_GRID[-1]):
        return np.nan
    return float(np.exp(_spline()(omega_b, np.log(omega_cdm))[0, 0]))


def rd_check(n=20, seed=0):
    """Compara la interpolación con CLASS directo en puntos al azar dentro de la grilla."""
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n):
        wb = rng.uniform(WB_GRID[0], WB_GRID[-1])
        wc = np.exp(rng.uniform(np.log(0.02), np.log(0.6)))
        errs.append(rd_interp(wb, wc) / rd_class(wb, wc) - 1)
    return np.max(np.abs(errs))


# ----------------------------------------------------------------------------------------------------
# chi^2
# ----------------------------------------------------------------------------------------------------
def bao_model(Om, h, b, omega_b, model='hs', bg=None):
    """Predicción de cada observable de BAO_TABLE (None si falla el fondo o r_d)."""
    omega_cdm = Om * h**2 - omega_b
    rd = rd_interp(omega_b, omega_cdm)
    if not np.isfinite(rd):
        return None, rd
    d = D.all_distances(Z_BAO, Om, h, b, model, bg)
    if d is None:
        return None, rd
    pred = np.empty(N_BAO)
    for i, k in enumerate(KIND_BAO):
        if k == 'DV/rd':
            pred[i] = d['D_V'][i] / rd
        elif k == 'DA/rd':
            pred[i] = d['D_A'][i] / rd
        elif k == 'DM/rd':
            pred[i] = d['D_M'][i] / rd
        elif k == 'DH/rd':
            pred[i] = d['D_H'][i] / rd
        elif k == 'H*rd':
            pred[i] = d['H'][i] * rd
    return pred, rd


def chi2_bao(Om, h, b, omega_b, model='hs', bg=None):
    pred, _ = bao_model(Om, h, b, omega_b, model, bg)
    if pred is None or not np.all(np.isfinite(pred)):
        return np.inf
    return float(np.sum(((VAL_BAO - pred) / ERR_BAO)**2))


if __name__ == '__main__':
    print('like_bao.py es un módulo de likelihood (BAO + r_d de CLASS); el MCMC se corre con: '
          'python scripts/MCMC_SNCC_pedro.py --datasets sn cc bao')
    print(f'{N_BAO} medidas de BAO, z en [{Z_BAO.min()}, {Z_BAO.max()}]')
    print(f'r_d(omega_b=0.02218, omega_cdm=0.12): interpolado {rd_interp(0.02218, 0.12):.3f} Mpc, '
          f'CLASS {rd_class(0.02218, 0.12):.3f} Mpc')
    print(f'max |error relativo| de la interpolación (20 puntos al azar): {rd_check():.1e}')
    print(f"chi2(LCDM, Om=0.3, h=0.68, omega_b=0.02218) = {chi2_bao(0.3, 0.68, 0.0, 0.02218, 'lcdm'):.2f}")
