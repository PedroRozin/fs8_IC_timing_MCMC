#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MCMC_MG_pedro.py
================

MCMC (emcee) sobre (Omega_m, h, b) del modelo f(R) de Hu-Sawicki (n = 1) con datos de
f*sigma_8(z) y corrección por cosmología fiducial (tipo Alcock-Paczynski).

Por defecto se hacen 4 corridas:
  * LCDM (Omega_m, h). En LCDM f(k,z) no depende de k (diferencias < 2e-6 entre
    k = 0.06 y 0.2 h/Mpc), así que una sola corrida sirve de referencia para todos los modos.
  * HS (Omega_m, h, b) con  f sigma_8(z) = f(k*, z) * sigma_8(z)  para cada modo
    k* in {0.06, 0.12, 0.2} h/Mpc  (--modes). f(k,z) = d ln delta_k / d ln a  sale de la
    ODE de perturbaciones y sigma_8(z) de integrar el espectro lineal (no es parámetro).

Física (la misma que en source/delta_solver_mg_pedro.py):
  * Fondo HS: sistema (x, y, v, Omega, r, Omega_r) en z desde z_ini_HS = 20 hasta 0.
  * delta'' = -(H'/H + 3/a) delta' + 3 Om G_eff(k,a) delta / (2 H^2 a^5), LCDM para z > 20.
  * Condiciones iniciales en a_ini = 0.02: red neuronal entrenada con CLASS (k en h/Mpc), para los
    100 modos en [0.01, 1] h/Mpc (sin cola de Eisenstein-Hu).
  * sigma_8(z): integral del espectro lineal con A_s y n_s fijos sobre esos 100 modos.

Eficiencia: fondo y perturbaciones en numba (todas las k en una sola ODE), red evaluada en
numpy, walkers en paralelo con multiprocessing.

Organización de salidas (cada corrida completa crea una carpeta nueva vN):
  outputs/mcmc/vN/
      config.json       ajustes, constantes físicas, priors, datos, commit de git, comando
      status.json       convergencia de cada cadena
      log.txt           registro de la corrida
      chains/           cadenas emcee (.h5) -> permiten --resume
      samples/          muestras post burn-in (.npz) + log-posterior
      stats/            estadísticas por corrida (.json) y summary.json con todas
      curves/           f sigma_8(z): mejor ajuste y bandas 68/95 (para el notebook)
      tables/           tabla LaTeX de restricciones
      figures/          figuras rápidas (las de paper: notebooks/MCMC_MG_results.ipynb)

Uso:
  python scripts/MCMC_MG_pedro.py --test            # validaciones y tiempos (~10 s)
  python scripts/MCMC_MG_pedro.py --quick           # pipeline completo con cadenas cortas (prueba)
  python scripts/MCMC_MG_pedro.py                   # corrida completa -> outputs/mcmc/vN
                                                    # (por defecto: h = 0.68 fijo, A_s libre con prior
                                                    #  de Planck, log10(b) uniforme en [-7, -3))
  python scripts/MCMC_MG_pedro.py --b-fixed 1e-4    # idem con b fijo en 1e-4 (muestrea Om y A_s)
  python scripts/MCMC_MG_pedro.py --h-free          # muestrea h en (0.622, 0.758)
  python scripts/MCMC_MG_pedro.py --as-prior fixed  # A_s fijo en 2e-9 (como v1/v2)
  python scripts/MCMC_MG_pedro.py --b-prior uniform # prior uniforme en b
  python scripts/MCMC_MG_pedro.py --resume v1       # retoma las cadenas de v1
  python scripts/MCMC_MG_pedro.py --plots-only v1   # rehace estadísticas, curvas, tablas y figuras
"""

import os

# Un hilo por proceso: la paralelización es sobre walkers (evita sobre-suscripción).
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import re
import sys
import json
import time
import shutil
import argparse
import warnings
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import numba as nb
from scipy.integrate import simpson, cumulative_trapezoid
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'source'))

from delta_solver_mg_pedro import DeltaSolver, DEFAULT_C, DEFAULT_Z_INI_HS  # noqa: E402
from main_functions import load_trained_regression_nn, load_nn_transforms, nn_input_features, nn_output_to_delta  # noqa: E402

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

# Red neuronal para las condiciones iniciales (la del paper). NN_ic_kdense_ai002_v3: entrenada con k en
# [5e-4, 1.5] h/Mpc (ln k como input), Omega_m in [0.084, 0.46], h in [0.62, 0.772] (cubren el prior) y
# a in [0.018, 0.024]. Error relativo en su control set (15% de las cosmologías, k_hor < k <= 1 h/Mpc,
# 0.019 <= a < 0.023): media ~2e-4, p99 ~1.4e-3, máximo ~4e-3.
NN_NAME = 'NN_ic_kdense_ai002_v3'
NN_BASE = REPO / 'outputs' / 'neural_networks'
A_INI = 0.02                      # a donde la red da (delta, delta'); entrenada en a in [0.018, 0.024]
Z_INI_HS = float(DEFAULT_Z_INI_HS)  # z donde arranca la grilla del fondo HS (para b >= B_BG_EARLY se integra desde Z_MG_ON)
# HS se prende en las perturbaciones desde el inicio de la integración (a = A_INI): G_eff(k, z) de HS actúa
# desde ahí. Para Z_INI_HS < z <= Z_MG_ON las perturbaciones usan el límite b -> 0 del fondo (H y r de LCDM, como
# background_hs para b < B_BG_SWITCH); el fondo HS numérico se usa en z <= Z_INI_HS. Contra el fondo HS integrado
# desde Z_MG_ON en toda la grilla: |dif| < 1e-5 en sigma_8 y f sigma_8 (todo el prior), con la mitad del costo.
# Antes (hasta 2026-12) G_eff recién se prendía en Z_INI_HS = 20: con b = 1, Omega_m = 0.1 eso subestimaba
# sigma_8 en ~0.9% (A_INI = 0.03).
Z_MG_ON = 1.0 / A_INI - 1.0
C_KMS = DEFAULT_C                 # velocidad de la luz [km/s]

# Espectro primordial: los mismos valores con los que CLASS generó la grilla de la red.
A_S = 2.0e-9
N_S = 0.965
K_PIVOT = 0.05                    # [1/Mpc]
R8 = 8.0                          # [Mpc/h]

# Constantes de fondo coherentes con CLASS (grilla de entrenamiento).
OMEGA_R_H2 = 4.18e-5              # Omega_r h^2 (fotones + 3.046 neutrinos sin masa)
OMEGA_B = 0.0486773497981088      # Omega_b fijo usado por CLASS en la grilla
T_CMB = 2.7255

# Grilla en k [h/Mpc]: todos los modos salen de la red (sin cola de Eisenstein-Hu) y se integran hasta K_NN_MAX.
# Cortar sigma_8 en k = 1 h/Mpc en lugar de 5 h/Mpc lo baja ~0.1% (0.15% con Omega_m = 0.45), igual con la red y con CLASS.
K_NN_MIN, K_NN_MAX, N_K_NN = 0.01, 1.0, 100

# Integradores.
BG_NZ = 20001                     # puntos de la grilla en z del fondo HS (dz = 1e-3)
RTOL_BG, ATOL_BG = 1e-10, 1e-12
RTOL_PERT, ATOL_PERT = 1e-8, 1e-12

# Priors planos pedidos.
PRIOR_OM = (0.1, 0.45)
PRIOR_H = (0.622, 0.758)
# b in [1e-6, 1): en 1e-6 la dependencia de escala entre k* = 0.06 y 0.2 h/Mpc es < 1% (casi LCDM) y en b ~ 0.2-1
# G_eff ya está saturado en 4/3. Antes (v4-v6) se usó [1e-7, 1e-3); en v1-v2, (1e-5, 1).
PRIOR_B = (1e-6, 1.0)                 # log10(b) in [-6, 0)
H_FIXED_DEFAULT = 0.68                # h fijo por defecto (--h-free para muestrearlo en PRIOR_H)
# Por debajo de este b el fondo HS difiere de LCDM en < 1e-5 y el escalarón oscila tan rápido que integrarlo
# es caro (costo ~ b^-1/2): se usa el fondo LCDM analítico con r(z) de LCDM (ver background_hs).
B_BG_SWITCH = 1e-5
# Arrancar el fondo HS con valores LCDM genera un transitorio en r (~4e-3 si se arranca en z = 20 con b = 1) que
# sesga sigma_8 y f sigma_8 en ~1.5e-3 (b = 1, Omega_m = 0.1; el sesgo escala ~ b). Para b >= B_BG_EARLY el fondo
# se integra desde Z_MG_ON (inicio de la integración de perturbaciones) y el transitorio decae antes de z = 20.
# Para b < B_BG_EARLY el sesgo es < 2e-5 y se arranca en Z_INI_HS (más barato: el escalarón oscila rápido).
B_BG_EARLY = 1e-2

# A_s: se muestrea x = ln(10^10 A_s). Prior gaussiano de Planck 2018 (TT,TE,EE+lowE+lensing, Tabla 2):
# 3.044 +- 0.014, recortado al intervalo PRIOR_LNAS. Con --as-prior flat es plano en PRIOR_LNAS.
AS_PLANCK = (3.044, 0.014)
PRIOR_LNAS = (2.5, 3.5)

# Referencia Planck 2018 (TT,TE,EE+lowE+lensing) solo para las figuras.
PLANCK18 = {'Om': 0.3153, 'h': 0.6736, 'sigma8': 0.8111}
# Priors gaussianos opcionales (--om-prior planck, --h-prior planck): Planck 2018 TT,TE,EE+lowE+lensing
# (Tabla 2 de Planck 2018 VI): Omega_m = 0.3153 +- 0.0073, H0 = 67.36 +- 0.54 km/s/Mpc. Se suman al prior plano.
OM_PLANCK = (0.3153, 0.0073)
H_PLANCK = (0.6736, 0.0054)


def set_b_range(lo, hi):
    """Cambia el intervalo de b (lo heredan los procesos hijos por fork). Se llama en main y al post-procesar."""
    global PRIOR_B
    PRIOR_B = (float(lo), float(hi))

# =============================================================================
# 2. DATOS f*sigma_8 (tabla del paper) Y MATRIZ DE COVARIANZA
# =============================================================================
# Columnas: índice, survey, z, fs8, error, Omega_m fiducial, referencia.
# Las filas con "--" en la tabla heredan la cosmología fiducial de la fila anterior
# (mismo survey). La corrección AP solo depende de Omega_m^fid (flat LCDM): h_fid
# se cancela en H*D_A y sigma_8^fid no entra en la corrección.
DATA_TABLE = [
    (1,  '6dFGS+SnIa',   0.02, 0.428,  0.0465, 0.300, 'huterer2017'),
    (2,  'SnIa+IRAS',    0.02, 0.398,  0.065,  0.300, 'turnbull2012, hudson2012'),
    (3,  '2MASS',        0.02, 0.314,  0.048,  0.266, 'davis2011, hudson2012'),
    (4,  'SDSS-veloc',   0.10, 0.370,  0.130,  0.300, 'feix2015'),
    (5,  'SDSS-MGS',     0.15, 0.490,  0.145,  0.310, 'howlett2015'),
    (6,  '2dFGRS',       0.17, 0.510,  0.060,  0.300, 'song2009'),
    (7,  'GAMA',         0.18, 0.360,  0.090,  0.270, 'blake2013'),
    (8,  'GAMA',         0.38, 0.440,  0.060,  0.270, 'blake2013'),
    (9,  'SDSS-LRG-200', 0.25, 0.3512, 0.0583, 0.250, 'samushia2012'),
    (10, 'SDSS-LRG-200', 0.37, 0.4602, 0.0378, 0.250, 'samushia2012'),
    (11, 'BOSS-LOWZ',    0.32, 0.384,  0.095,  0.274, 'sanchez2014'),
    (12, 'SDSS-CMASS',   0.59, 0.488,  0.060,  0.307, 'chuang2016'),
    (13, 'WiggleZ',      0.44, 0.413,  0.080,  0.270, 'blake2011'),
    (14, 'WiggleZ',      0.60, 0.390,  0.063,  0.270, 'blake2011'),
    (15, 'WiggleZ',      0.73, 0.437,  0.072,  0.270, 'blake2011'),
    (16, 'Vipers PDR-2', 0.60, 0.550,  0.120,  0.300, 'pezzotta2017'),
    (17, 'Vipers PDR-2', 0.86, 0.400,  0.110,  0.300, 'pezzotta2017'),
    (18, 'FastSound',    1.40, 0.482,  0.116,  0.270, 'okumura2016'),
]
Z_DATA = np.array([row[2] for row in DATA_TABLE])
FS8_DATA = np.array([row[3] for row in DATA_TABLE])
ERR_DATA = np.array([row[4] for row in DATA_TABLE])
OM_FID = np.array([row[5] for row in DATA_TABLE])
N_DATA = len(Z_DATA)

# Covarianza: diagonal salvo el bloque de WiggleZ (Blake et al. 2012), filas 13-15.
COV = np.diag(ERR_DATA**2)
WIGGLEZ_IDX = np.array([12, 13, 14])
COV[np.ix_(WIGGLEZ_IDX, WIGGLEZ_IDX)] = 1e-3 * np.array([[6.400, 2.570, 0.000],
                                                         [2.570, 3.969, 2.540],
                                                         [0.000, 2.540, 5.184]])
COV_INV = np.linalg.inv(COV)
COV_BASE = COV.copy()
ERR_SCALE = 1.0


def set_err_scale(f):
    """Escala todos los errores (y la covarianza de WiggleZ) por f: C -> f^2 C. Los valores centrales no cambian.
    Se llama antes de crear el Pool (los procesos hijos heredan COV_INV por fork) y al post-procesar."""
    global COV, COV_INV, ERR_SCALE
    ERR_SCALE = float(f)
    COV = COV_BASE * ERR_SCALE**2
    COV_INV = np.linalg.inv(COV)


def _E_lcdm_fid(z, Om):
    """H(z)/H0 de la cosmología fiducial (flat LCDM, radiación despreciable a z < 1.5)."""
    return np.sqrt(Om * (1 + z)**3 + 1 - Om)


def _HDA_fid():
    """H(z)*D_A(z) fiducial para cada punto (en unidades de c, sin H0 ni 1+z: se cancelan)."""
    zz = np.linspace(0.0, Z_DATA.max(), 4001)
    out = np.empty(N_DATA)
    for i in range(N_DATA):
        chi = cumulative_trapezoid(1.0 / _E_lcdm_fid(zz, OM_FID[i]), zz, initial=0.0)
        out[i] = _E_lcdm_fid(Z_DATA[i], OM_FID[i]) * np.interp(Z_DATA[i], zz, chi)
    return out


HDA_FID = _HDA_fid()

# =============================================================================
# 3. NÚCLEOS NUMBA (mismas ecuaciones que DeltaSolver)
# =============================================================================
# Coeficientes Dormand-Prince 5(4)
_A21 = 1 / 5
_A31, _A32 = 3 / 40, 9 / 40
_A41, _A42, _A43 = 44 / 45, -56 / 15, 32 / 9
_A51, _A52, _A53, _A54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
_A61, _A62, _A63, _A64, _A65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
_B1, _B3, _B4, _B5, _B6 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
_E1, _E3, _E4, _E5, _E6, _E7 = (71 / 57600, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


@nb.njit(cache=True)
def _hs_rhs(z, X, b, out):
    """DeltaSolver.F: sistema de Friedmann de Hu-Sawicki en z."""
    x, y, v, Om, r, Or = X[0], X[1], X[2], X[3], X[4], X[5]
    d = 1.0 + z
    g = (r + b) * ((r + b)**2 - 2.0 * b) / (4.0 * b * r)
    out[0] = (-Om - 2 * v + x + 4 * y + x * v + x * x) / d
    out[1] = -(v * x * g - x * y + 4 * y - 2 * y * v) / d
    out[2] = -v * (x * g + 4 - 2 * v) / d
    out[3] = Om * (-1 + 2 * v + x) / d
    out[4] = -r * g * x / d
    out[5] = Or * (2 * v + x) / d


@nb.njit(cache=True)
def _integrate_hs_bg(y0, b, z_grid, rtol, atol):
    """Integra el fondo HS de z_grid[0] a z_grid[-1] (decreciente). Devuelve X y dX/dz en la grilla."""
    n = y0.shape[0]
    ng = z_grid.shape[0]
    Y = np.empty((ng, n))
    F = np.empty((ng, n))
    y = y0.copy()
    z = z_grid[0]
    k1 = np.empty(n); k2 = np.empty(n); k3 = np.empty(n); k4 = np.empty(n)
    k5 = np.empty(n); k6 = np.empty(n); k7 = np.empty(n)
    yt = np.empty(n); ynew = np.empty(n)
    _hs_rhs(z, y, b, k1)
    for i in range(n):
        Y[0, i] = y[i]
        F[0, i] = k1[i]
    j = 1
    h = -1e-4
    z_end = z_grid[ng - 1]
    while j < ng:
        if z + h < z_end:
            h = z_end - z
        if abs(h) < 1e-14:
            return Y, F, False
        for i in range(n): yt[i] = y[i] + h * _A21 * k1[i]
        _hs_rhs(z + h / 5, yt, b, k2)
        for i in range(n): yt[i] = y[i] + h * (_A31 * k1[i] + _A32 * k2[i])
        _hs_rhs(z + 3 * h / 10, yt, b, k3)
        for i in range(n): yt[i] = y[i] + h * (_A41 * k1[i] + _A42 * k2[i] + _A43 * k3[i])
        _hs_rhs(z + 4 * h / 5, yt, b, k4)
        for i in range(n): yt[i] = y[i] + h * (_A51 * k1[i] + _A52 * k2[i] + _A53 * k3[i] + _A54 * k4[i])
        _hs_rhs(z + 8 * h / 9, yt, b, k5)
        for i in range(n): yt[i] = y[i] + h * (_A61 * k1[i] + _A62 * k2[i] + _A63 * k3[i] + _A64 * k4[i] + _A65 * k5[i])
        _hs_rhs(z + h, yt, b, k6)
        for i in range(n): ynew[i] = y[i] + h * (_B1 * k1[i] + _B3 * k3[i] + _B4 * k4[i] + _B5 * k5[i] + _B6 * k6[i])
        _hs_rhs(z + h, ynew, b, k7)
        err = 0.0
        for i in range(n):
            e = h * (_E1 * k1[i] + _E3 * k3[i] + _E4 * k4[i] + _E5 * k5[i] + _E6 * k6[i] + _E7 * k7[i])
            sc = atol + rtol * max(abs(y[i]), abs(ynew[i]))
            err += (e / sc)**2
        err = np.sqrt(err / n)
        if not np.isfinite(err):
            return Y, F, False
        if err <= 1.0:
            znew = z + h
            while j < ng and z_grid[j] >= znew - 1e-14:
                th = (z_grid[j] - z) / h  # salida densa: Hermite cúbico
                h00 = 2 * th**3 - 3 * th**2 + 1; h10 = th**3 - 2 * th**2 + th
                h01 = -2 * th**3 + 3 * th**2;    h11 = th**3 - th**2
                for i in range(n):
                    Y[j, i] = h00 * y[i] + h10 * h * k1[i] + h01 * ynew[i] + h11 * h * k7[i]
                _hs_rhs(z_grid[j], Y[j], b, F[j])
                j += 1
            z = znew
            for i in range(n):
                y[i] = ynew[i]
                k1[i] = k7[i]
            fac = 0.9 * err**(-0.2) if err > 0 else 5.0
            h *= min(5.0, max(0.2, fac))
        else:
            h *= max(0.2, 0.9 * err**(-0.2))
    return Y, F, True


@nb.njit(cache=True)
def _pert_rhs(a, y, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, out):
    """DeltaSolver.delta_mg / delta_lcdm vectorizado en k. y = [delta_k..., delta'_k...]."""
    z = 1.0 / a - 1.0
    zp = 1.0 + z
    use_hs = mg and z <= zHS
    if use_hs and z > z0g:
        # antes de la grilla del fondo HS: límite b -> 0 (H y r de LCDM; ver background_hs)
        H = np.sqrt(Or * zp**4 + Om * zp**3 + OL)
        dHdz = 0.5 * (3 * Om * zp**2 + 4 * Or * zp**3) / H
        r = (Om * zp**3 + 4.0 * OL) / OL
    elif use_hs:
        u = (z0g - z) / dzg
        i0 = int(u)
        if i0 >= Hg.shape[0] - 1:
            i0 = Hg.shape[0] - 2
        if i0 < 0:
            i0 = 0
        w = u - i0
        H = Hg[i0] * (1 - w) + Hg[i0 + 1] * w
        dHdz = dHg[i0] * (1 - w) + dHg[i0 + 1] * w
        r = rg[i0] * (1 - w) + rg[i0 + 1] * w
    else:
        H = np.sqrt(Or * zp**4 + Om * zp**3 + OL)
        dHdz = 0.5 * (3 * Om * zp**2 + 4 * Or * zp**3) / H
        r = 0.0
    t1 = -dHdz * zp * zp / H + 3.0 / a          # H'/H + 3/a, con H' = dH/da
    t2 = 1.5 * Om / (H * H * a**5)
    if use_hs:
        q = 1.0 + r / b
        FR = 1.0 - 2.0 / (b * q * q)
        FRR = 4.0 / (lam * b * b * q**3)
        m = FRR / FR
        for i in range(nk):
            eps = m * k2[i] * zp * zp
            Ge = (1.0 + eps / (3.0 * eps + 1.0)) / FR   # = 1/F_R (1 + 1/(3 + 1/eps))
            out[i] = y[nk + i]
            out[nk + i] = -t1 * y[nk + i] + t2 * Ge * y[i]
    else:
        for i in range(nk):
            out[i] = y[nk + i]
            out[nk + i] = -t1 * y[nk + i] + t2 * y[i]


@nb.njit(cache=True)
def _integrate_pert(y0, a_start, a_out, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, rtol, atol):
    """Integra delta(k,a) para todos los k a la vez. a_out creciente. Devuelve (n_a, 2 n_k)."""
    n = y0.shape[0]
    nk = n // 2
    no = a_out.shape[0]
    Y = np.empty((no, n))
    y = y0.copy()
    a = a_start
    k1 = np.empty(n); k2_ = np.empty(n); k3 = np.empty(n); k4 = np.empty(n)
    k5 = np.empty(n); k6 = np.empty(n); k7 = np.empty(n)
    yt = np.empty(n); ynew = np.empty(n)
    _pert_rhs(a, y, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k1)
    j = 0
    while j < no and a_out[j] <= a + 1e-15:
        for i in range(n):
            Y[j, i] = y[i]
        j += 1
    h = 1e-4
    a_end = a_out[no - 1]
    while j < no:
        if a + h > a_end:
            h = a_end - a
        if h < 1e-14:
            return Y, False
        for i in range(n): yt[i] = y[i] + h * _A21 * k1[i]
        _pert_rhs(a + h / 5, yt, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k2_)
        for i in range(n): yt[i] = y[i] + h * (_A31 * k1[i] + _A32 * k2_[i])
        _pert_rhs(a + 3 * h / 10, yt, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k3)
        for i in range(n): yt[i] = y[i] + h * (_A41 * k1[i] + _A42 * k2_[i] + _A43 * k3[i])
        _pert_rhs(a + 4 * h / 5, yt, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k4)
        for i in range(n): yt[i] = y[i] + h * (_A51 * k1[i] + _A52 * k2_[i] + _A53 * k3[i] + _A54 * k4[i])
        _pert_rhs(a + 8 * h / 9, yt, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k5)
        for i in range(n): yt[i] = y[i] + h * (_A61 * k1[i] + _A62 * k2_[i] + _A63 * k3[i] + _A64 * k4[i] + _A65 * k5[i])
        _pert_rhs(a + h, yt, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k6)
        for i in range(n): ynew[i] = y[i] + h * (_B1 * k1[i] + _B3 * k3[i] + _B4 * k4[i] + _B5 * k5[i] + _B6 * k6[i])
        _pert_rhs(a + h, ynew, nk, k2, Om, Or, OL, lam, b, mg, zHS, z0g, dzg, Hg, dHg, rg, k7)
        err = 0.0
        for i in range(n):
            e = h * (_E1 * k1[i] + _E3 * k3[i] + _E4 * k4[i] + _E5 * k5[i] + _E6 * k6[i] + _E7 * k7[i])
            sc = atol + rtol * max(abs(y[i]), abs(ynew[i]))
            err += (e / sc)**2
        err = np.sqrt(err / n)
        if not np.isfinite(err):
            return Y, False
        if err <= 1.0:
            anew = a + h
            while j < no and a_out[j] <= anew + 1e-15:
                th = (a_out[j] - a) / h
                h00 = 2 * th**3 - 3 * th**2 + 1; h10 = th**3 - 2 * th**2 + th
                h01 = -2 * th**3 + 3 * th**2;    h11 = th**3 - th**2
                for i in range(n):
                    Y[j, i] = h00 * y[i] + h10 * h * k1[i] + h01 * ynew[i] + h11 * h * k7[i]
                j += 1
            a = anew
            for i in range(n):
                y[i] = ynew[i]
                k1[i] = k7[i]
            fac = 0.9 * err**(-0.2) if err > 0 else 5.0
            h *= min(5.0, max(0.2, fac))
        else:
            h *= max(0.2, 0.9 * err**(-0.2))
    return Y, True


# =============================================================================
# 4. FONDO
# =============================================================================
_ZG = np.linspace(Z_INI_HS, 0.0, BG_NZ)        # grilla decreciente en z
_DZG = _ZG[0] - _ZG[1]
_DUMMY = np.ones(3)


def background_hs(Om, h, b):
    """Fondo HS en la grilla _ZG: H/H0, dH/dz y r. Devuelve None si falla.

    Para b < B_BG_SWITCH se usa el límite b -> 0 del sistema: H(z) de LCDM y
    r(z) = (Om (1+z)^3 + 4 Om_L) / Om_L (la misma expresión que DeltaSolver.condiciones_iniciales).
    G_eff sigue siendo el de HS con ese r(z): la modificación del crecimiento se conserva.
    Para b >= B_BG_EARLY el fondo arranca (con valores LCDM) en Z_MG_ON y se integra hasta Z_INI_HS antes de
    la grilla, para que el transitorio inicial no llegue a z <= Z_INI_HS.
    """
    Or = OMEGA_R_H2 / h**2
    if b < B_BG_SWITCH:
        OL = 1.0 - Om - Or
        zp = 1.0 + _ZG
        # Límite b -> 0 exacto de DeltaSolver.H_HS = sqrt(r/(2v) Om_L) con v, r de LCDM: da E_LCDM(z).
        H = np.sqrt(Or * zp**4 + Om * zp**3 + OL)
        dHdz = 0.5 * (3 * Om * zp**2 + 4 * Or * zp**3) / H
        return {'H': H, 'dHdz': dHdz, 'r': (Om * zp**3 + 4 * OL) / OL}
    z_start = Z_MG_ON if (b >= B_BG_EARLY and Z_MG_ON > Z_INI_HS) else Z_INI_HS
    ds = DeltaSolver(Om_m_0=Om, Om_r_0=Or, b=b, h=h, z_ini_HS=z_start)
    y0 = np.asarray(ds.condiciones_iniciales(), dtype=float)
    if z_start > Z_INI_HS:
        # tramo previo z_start -> Z_INI_HS: el transitorio de arrancar con valores LCDM decae antes de la grilla
        Y0, _, ok = _integrate_hs_bg(y0, b, np.array([z_start, Z_INI_HS]), RTOL_BG, ATOL_BG)
        if not ok:
            return None
        y0 = Y0[-1].copy()
    Y, F, ok = _integrate_hs_bg(y0, b, _ZG, RTOL_BG, ATOL_BG)
    if not ok:
        return None
    x, v, r = Y[:, 0], Y[:, 2], Y[:, 4]
    H = np.sqrt(r / (2 * v) * ds.Om_l_0)                      # DeltaSolver.H_HS
    dHdz = ds.dH_dz(_ZG, r, v, x)                             # DeltaSolver.dH_dz (misma función, vectorizada)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(dHdz)) and np.all(H > 0)):
        return None
    return {'H': H, 'dHdz': dHdz, 'r': r.copy()}


def HDA_model(Om, h, bg):
    """H(z)*D_A(z) del modelo en los z de los datos (unidades de c/H0, sin 1+z)."""
    if bg is None:  # LCDM analítico
        Or = OMEGA_R_H2 / h**2
        zz = np.linspace(0.0, Z_DATA.max(), 4001)
        E = np.sqrt(Or * (1 + zz)**4 + Om * (1 + zz)**3 + 1 - Om - Or)
    else:
        zz = _ZG[::-1]
        E = bg['H'][::-1]
    chi = cumulative_trapezoid(1.0 / E, zz, initial=0.0)
    return np.interp(Z_DATA, zz, E) * np.interp(Z_DATA, zz, chi)


# =============================================================================
# 5. CONDICIONES INICIALES (red neuronal en todos los modos)
# =============================================================================
class _NumpyNN:
    """Copia en numpy (float64) de la red entrenada: se carga una vez, sin torch en el loop."""

    def __init__(self, name=NN_NAME, base=NN_BASE):
        model, self.scaler_X, self.scaler_y, _ = load_trained_regression_nn(name, base_path=str(base), map_location='cpu')
        self.transforms = load_nn_transforms(name, base_path=str(base))   # redes viejas: k lineal, targets crudos
        self.torch_model = model
        self.ops = []
        for layer in model.network:
            kind = layer.__class__.__name__
            if kind == 'Linear':
                self.ops.append(('lin', layer.weight.detach().double().numpy().T.copy(),
                                 layer.bias.detach().double().numpy().copy()))
            elif kind == 'LayerNorm':
                self.ops.append(('ln', layer.weight.detach().double().numpy().copy(),
                                 layer.bias.detach().double().numpy().copy(), float(layer.eps)))
            elif kind in ('Tanh', 'ReLU', 'SiLU', 'GELU'):
                self.ops.append((kind,))
            elif kind == 'Dropout':
                continue
            else:
                raise ValueError(f'Capa no soportada: {kind}')

    def __call__(self, a, kh, h, Om):
        """Input de la red: (a, k [h/Mpc], h, Omega_m). Output: (delta_m, d delta_m / da)."""
        kh = np.atleast_1d(kh).astype(float)
        X = nn_input_features(np.full_like(kh, a), kh, np.full_like(kh, h), np.full_like(kh, Om), self.transforms['k_input'])
        x = self.scaler_X.transform(X)
        for op in self.ops:
            if op[0] == 'lin':
                x = x @ op[1] + op[2]
            elif op[0] == 'ln':
                mu = x.mean(axis=1, keepdims=True)
                var = x.var(axis=1, keepdims=True)
                x = (x - mu) / np.sqrt(var + op[3]) * op[1] + op[2]
            elif op[0] == 'Tanh':
                x = np.tanh(x)
            elif op[0] == 'ReLU':
                x = np.maximum(x, 0.0)
            elif op[0] == 'SiLU':
                x = x / (1.0 + np.exp(-x))
            elif op[0] == 'GELU':
                from scipy.special import erf
                x = 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))
        y = self.scaler_y.inverse_transform(x)
        return nn_output_to_delta(y, np.full_like(kh, a), self.transforms['targets'])


_NN = None


def get_nn():
    global _NN
    if _NN is None:
        _NN = _NumpyNN()
    return _NN


def T_EH_nowiggle(k_Mpc, Om, h, Ob=OMEGA_B):
    """Función de transferencia de Eisenstein & Hu (1998) sin oscilaciones (ec. 26-31). k en 1/Mpc."""
    th = T_CMB / 2.7
    wm, wb, fb = Om * h * h, Ob * h * h, Ob / Om
    s = 44.5 * np.log(9.83 / wm) / np.sqrt(1 + 10 * wb**0.75)
    alpha = 1 - 0.328 * np.log(431 * wm) * fb + 0.38 * np.log(22.3 * wm) * fb**2
    gamma = Om * h * (alpha + (1 - alpha) / (1 + (0.43 * k_Mpc * s)**4))
    q = k_Mpc / h * th**2 / gamma
    L0 = np.log(2 * np.e + 1.8 * q)
    C0 = 14.2 + 731 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q * q)


KH_NN = np.geomspace(K_NN_MIN, K_NN_MAX, N_K_NN)
KH_ALL = KH_NN                    # sin cola: todos los modos integrados salen de la red
LNKH_ALL = np.log(KH_ALL)


def initial_conditions(Om, h):
    """delta(k, a_ini) y delta'(k, a_ini) en KH_ALL [h/Mpc], normalización de CLASS (R = 1)."""
    return get_nn()(A_INI, KH_NN, h, Om)


# =============================================================================
# 6. TEORÍA: sigma_8(z), f(k,z), f*sigma_8(z)
# =============================================================================
def _window(x):
    return 3.0 * (np.sin(x) - x * np.cos(x)) / x**3


# Peso del integrando de sigma_8 en d ln k:  A_s (k/k_p)^(n_s-1) W^2(k R8)
#  sigma_8^2(z) = int d ln k  A_s (k/k_p)^(n_s-1) |delta(k,z)|^2 W^2(kR),
#  equivalente a (1/2pi^2) int dk k^2 P(k,z) W^2 con P = (2 pi^2/k^3) P_R(k) |delta|^2.
#  k R8 = (k en h/Mpc) * (8 Mpc/h): no hace falta ningún factor de h.
def _sigma_weights(h, A_s=A_S):
    k_Mpc = KH_ALL * h
    return A_s * (k_Mpc / K_PIVOT)**(N_S - 1) * _window(KH_ALL * R8)**2


def theory(Om, h, b, z_out, model='hs', fs8_def='k', k_fs8=0.12, A_s=A_S, return_details=False, bg=None):
    """
    Predicciones en los redshifts z_out.

    fs8_def = 'k' (por defecto): f(k*, z) sigma_8(z), con f(k,z) = d ln delta_k / d ln a = a delta'/delta
        evaluado en k* = k_fs8 [h/Mpc] y sigma_8(z) de la integral sobre todo k.
    fs8_def = 'eff': f sigma_8 = d sigma_8 / d ln a, es decir f = d ln sigma_8 / d ln a como en
        Planck 2015 XIV (arXiv:1502.01590, ec. 11). Derivando sigma_8^2 bajo la integral:
        d sigma_8 / d ln a = [int d ln k  w(k) delta(k,z) a delta'(k,z)] / sigma_8(z),
        un promedio de f(k,z) pesado por la contribución de cada k a sigma_8^2.
    """
    z_out = np.atleast_1d(np.asarray(z_out, dtype=float))
    a_req = np.unique(np.concatenate([1.0 / (1.0 + z_out), [1.0]]))
    Or = OMEGA_R_H2 / h**2
    OL = 1.0 - Om - Or
    mg = (model == 'hs')
    if mg:
        if bg is None:                     # se puede pasar un fondo ya calculado (likelihood conjunta)
            bg = background_hs(Om, h, b)
        if bg is None:
            return None
        Hg, dHg, rg = bg['H'], bg['dHdz'], bg['r']
        lam = 3.0 * (h * 100.0)**2 * (1.0 - Om - Or) / C_KMS**2  # [1/Mpc^2], como en DeltaSolver.Geff (Om_L)
    else:
        bg = None
        Hg = dHg = rg = _DUMMY
        lam, b = 1.0, 1.0
    d0, dp0 = initial_conditions(Om, h)
    k2 = (KH_ALL * h)**2                                       # G_eff usa k en 1/Mpc
    Y, ok = _integrate_pert(np.concatenate([d0, dp0]), A_INI, a_req, k2, Om, Or, OL, lam, b, mg,
                            Z_MG_ON, _ZG[0], _DZG, Hg, dHg, rg, RTOL_PERT, ATOL_PERT)
    if not ok or not np.all(np.isfinite(Y)):
        return None
    nk = KH_ALL.size
    delta = Y[:, :nk]                                          # (n_a, n_k)
    adelta_p = a_req[:, None] * Y[:, nk:]                      # a delta' = d delta / d ln a
    w = _sigma_weights(h, A_s)          # sigma_8 ∝ sqrt(A_s); f(k,z) no depende de A_s
    sig2 = simpson(w * delta**2, x=LNKH_ALL, axis=1)
    sigma8_a = np.sqrt(sig2)
    if fs8_def == 'eff':
        fs8_a = simpson(w * delta * adelta_p, x=LNKH_ALL, axis=1) / sigma8_a
    else:
        f_k = adelta_p / delta
        fs8_a = np.array([np.interp(np.log(k_fs8), LNKH_ALL, f_k[i]) for i in range(a_req.size)]) * sigma8_a
    idx = np.searchsorted(a_req, 1.0 / (1.0 + z_out))
    out = {'fs8': fs8_a[idx], 'sigma8_z': sigma8_a[idx], 'sigma8_0': sigma8_a[-1], 'bg': bg}
    if return_details:
        out.update({'a': a_req, 'delta': delta, 'adelta_p': adelta_p, 'kh': KH_ALL})
    return out



# =============================================================================
# 7. LIKELIHOOD, PRIOR, POSTERIOR
# =============================================================================
# Ajustes de la corrida actual. Se fijan ANTES de crear el Pool: los procesos hijos los heredan por fork.
SETTINGS = {'model': 'hs', 'log_b': True, 'as_prior': 'planck', 'h_fixed': H_FIXED_DEFAULT, 'b_fixed': None,
            'fs8_def': 'k', 'k_fs8': 0.12, 'ap': 'divide'}


def pkw(d):
    """Qué parámetros están libres/fijos, leído de un cfg o settings (corridas viejas: h y b libres, A_s fijo)."""
    return {'as_prior': d.get('as_prior', 'fixed'), 'h_fixed': d.get('h_fixed'), 'b_fixed': d.get('b_fixed')}


def param_names(model, log_b, as_prior='fixed', h_fixed=None, b_fixed=None):
    """Orden de theta: Om, [h], [b o log10b], [lnAs = ln(10^10 A_s)]. Los parámetros fijos no entran."""
    names = ['Om']
    if h_fixed is None:
        names.append('h')
    if model == 'hs' and b_fixed is None:
        names.append('log10b' if log_b else 'b')
    if as_prior != 'fixed':
        names.append('lnAs')
    return names


def unpack(theta, model, log_b, as_prior='fixed', h_fixed=None, b_fixed=None):
    """Devuelve (Om, h, b, A_s) completando con los valores fijos."""
    v = dict(zip(param_names(model, log_b, as_prior, h_fixed, b_fixed), theta))
    h = v['h'] if h_fixed is None else h_fixed
    if model == 'lcdm':
        b = 0.0
    elif b_fixed is not None:
        b = b_fixed
    else:
        b = 10.0**v['log10b'] if log_b else v['b']
    A_s = 1e-10 * np.exp(v['lnAs']) if as_prior != 'fixed' else A_S
    return v['Om'], h, b, A_s


def log_prior(theta, model, log_b, as_prior='fixed', h_fixed=None, b_fixed=None):
    v = dict(zip(param_names(model, log_b, as_prior, h_fixed, b_fixed), theta))
    if not PRIOR_OM[0] < v['Om'] < PRIOR_OM[1]:
        return -np.inf
    if 'h' in v and not PRIOR_H[0] < v['h'] < PRIOR_H[1]:
        return -np.inf
    if 'log10b' in v and not np.log10(PRIOR_B[0]) <= v['log10b'] < np.log10(PRIOR_B[1]):
        return -np.inf
    if 'b' in v and not PRIOR_B[0] <= v['b'] < PRIOR_B[1]:
        return -np.inf
    lp = 0.0
    if 'lnAs' in v:
        x = v['lnAs']
        if not (PRIOR_LNAS[0] < x < PRIOR_LNAS[1]):
            return -np.inf
        if as_prior == 'planck':
            lp -= 0.5 * ((x - AS_PLANCK[0]) / AS_PLANCK[1])**2
    return lp


def ap_factor(Om, h, bg):
    """q_i = H(z_i) D_A(z_i) / [H^fid(z_i) D_A^fid(z_i)] (Kazantzidis & Perivolaropoulos 2018, ec. 7)."""
    return HDA_model(Om, h, bg) / HDA_FID


def fs8_observed(theta, settings=None):
    """Predicción comparable con los datos: f sigma_8 del modelo con la corrección fiducial aplicada."""
    s = SETTINGS if settings is None else settings
    Om, h, b, A_s = unpack(theta, s['model'], s['log_b'], **pkw(s))
    th = theory(Om, h, b, Z_DATA, model=s['model'], fs8_def=s['fs8_def'], k_fs8=s['k_fs8'], A_s=A_s)
    if th is None:
        return None, None
    fs8_model = th['fs8']
    if s['ap'] == 'divide':      # Kazantzidis & Perivolaropoulos (2018), ec. 27
        fs8_model = fs8_model / ap_factor(Om, h, th['bg'])
    elif s['ap'] == 'multiply':  # convención usada en scripts/MCMC_num.py
        fs8_model = fs8_model * ap_factor(Om, h, th['bg'])
    return fs8_model, th


def chi2_and_derived(theta, settings=None):
    fs8_model, th = fs8_observed(theta, settings)
    if fs8_model is None:
        return np.inf, np.nan
    V = FS8_DATA - fs8_model
    return float(V @ COV_INV @ V), float(th['sigma8_0'])


def log_posterior(theta):
    """Para emcee: devuelve (log P, sigma8(z=0), chi2); los dos últimos se guardan como blobs."""
    s = SETTINGS
    lp = log_prior(theta, s['model'], s['log_b'], **pkw(s))
    if not np.isfinite(lp):
        return -np.inf, np.nan, np.nan
    # priors gaussianos opcionales en Omega_m y h (además del prior plano)
    if s.get('om_gauss') or (s.get('h_gauss') and s.get('h_fixed') is None):
        Om, h, _, _ = unpack(theta, s['model'], s['log_b'], **pkw(s))
        if s.get('om_gauss'):
            lp -= 0.5 * ((Om - s['om_gauss'][0]) / s['om_gauss'][1])**2
        if s.get('h_gauss') and s.get('h_fixed') is None:
            lp -= 0.5 * ((h - s['h_gauss'][0]) / s['h_gauss'][1])**2
    chi2, s8 = chi2_and_derived(theta)
    if not np.isfinite(chi2):
        return -np.inf, np.nan, np.nan
    return lp - 0.5 * chi2, s8, chi2


def _neg_logpost(theta):
    lp = log_posterior(theta)[0]
    return 1e30 if not np.isfinite(lp) else -lp


def find_best_fit(starts, maxiter=4000):
    """Nelder-Mead desde varios puntos; devuelve el mejor."""
    best = None
    for x0 in starts:
        res = minimize(_neg_logpost, np.asarray(x0, float), method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': maxiter, 'maxfev': 2 * maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return best


# =============================================================================
# 8. CORRIDAS, CARPETAS Y REGISTRO
# =============================================================================
DEFAULT_MODES = (0.06, 0.12, 0.2)   # [h/Mpc]
LCDM_K = 0.12                      # k usado en LCDM (irrelevante: f no depende de k en LCDM)
SUBDIRS = ('chains', 'samples', 'stats', 'curves', 'tables', 'figures')
N_BAND = 200                       # muestras del posterior para las bandas de f sigma_8(z)
Z_CURVES = np.linspace(0.0, 1.6, 161)

_LOG_PATH = None


def log(msg):
    """Imprime sin romper las barras de tqdm y guarda en log.txt de la corrida."""
    tqdm.write(msg)
    if _LOG_PATH is not None:
        with open(_LOG_PATH, 'a') as fh:
            fh.write(msg + '\n')


def make_runs(fs8_def, modes, include_lcdm=True):
    runs = []
    if include_lcdm:
        runs.append({'name': 'lcdm', 'model': 'lcdm', 'fs8_def': fs8_def,
                     'k_fs8': LCDM_K if fs8_def == 'k' else None})
    if fs8_def == 'eff':
        runs.append({'name': 'hs_eff', 'model': 'hs', 'fs8_def': 'eff', 'k_fs8': None})
    else:
        for k in sorted(modes):
            runs.append({'name': f'hs_k{k:g}', 'model': 'hs', 'fs8_def': 'k', 'k_fs8': float(k)})
    return runs


def run_settings(run, cfg):
    return {'om_gauss': cfg.get('om_gauss'), 'h_gauss': cfg.get('h_gauss'), 'model': run['model'], 'log_b': bool(cfg['log_b']), **pkw(cfg), 'fs8_def': run['fs8_def'],
            'k_fs8': run['k_fs8'] if run['k_fs8'] is not None else LCDM_K, 'ap': cfg['ap']}


def list_versions(root):
    vs = [p for p in Path(root).glob('v*') if p.is_dir() and re.fullmatch(r'v\d+', p.name)]
    return sorted(vs, key=lambda p: int(p.name[1:]))


def new_version_dir(root):
    vs = list_versions(root)
    n = int(vs[-1].name[1:]) + 1 if vs else 1
    d = Path(root) / f'v{n}'
    for sub in SUBDIRS:
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def resolve_run_dir(root, spec):
    """spec: None/'latest' -> última vN; 'v3' -> root/v3; o una ruta."""
    if spec in (None, 'latest'):
        vs = list_versions(root)
        if not vs:
            raise SystemExit(f'No hay corridas vN en {root}.')
        return vs[-1]
    p = Path(spec)
    if not p.is_absolute() and not p.exists():
        p = Path(root) / spec
    if not p.exists():
        raise SystemExit(f'No existe la carpeta de corrida {p}.')
    return p


def _git_commit():
    try:
        sha = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'scripts', 'source'], cwd=REPO,
                               capture_output=True, text=True).stdout.strip() != ''
        return sha + (' (con cambios sin commitear)' if dirty else '')
    except Exception:
        return 'desconocido'


def write_config(run_dir, cfg, runs):
    info = {
        'created': datetime.now().isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv),
        'git_commit': _git_commit(),
        'settings': cfg,
        'runs': runs,
        'physics': {'nn_name': NN_NAME, 'a_ini': A_INI, 'z_ini_HS': Z_INI_HS, 'z_mg_on': Z_MG_ON, 'A_s': A_S, 'n_s': N_S,
                    'k_pivot_1/Mpc': K_PIVOT, 'R8_Mpc/h': R8, 'Omega_r_h2': OMEGA_R_H2, 'Omega_b': OMEGA_B,
                    'k_nn_h/Mpc': [K_NN_MIN, K_NN_MAX, N_K_NN], 'k_tail': None,
                    'rtol_bg': RTOL_BG, 'rtol_pert': RTOL_PERT},
        'priors': {'Om': PRIOR_OM, 'h': PRIOR_H, 'b': PRIOR_B,
                   'Om_gauss': cfg.get('om_gauss'), 'h_gauss': cfg.get('h_gauss'), 'b_prior': 'log10-uniform' if cfg['log_b'] else 'uniform',
                   'b_lcdm_background_below': B_BG_SWITCH,
                   'lnAs_prior': cfg.get('as_prior', 'fixed'), 'lnAs_planck_mean_sigma': AS_PLANCK,
                   'lnAs_range': PRIOR_LNAS, 'h_fixed': cfg.get('h_fixed'), 'b_fixed': cfg.get('b_fixed')},
        'data': [{'index': r[0], 'survey': r[1], 'z': r[2], 'fs8': r[3], 'err': r[4], 'Om_fid': r[5], 'ref': r[6]}
                 for r in DATA_TABLE],
        'wigglez_cov_idx': WIGGLEZ_IDX.tolist(),
        'cov': COV.tolist(),
    }
    with open(Path(run_dir) / 'config.json', 'w') as fh:
        json.dump(info, fh, indent=2)


def read_config(run_dir):
    with open(Path(run_dir) / 'config.json') as fh:
        return json.load(fh)


def _update_status(run_dir, name, entry):
    path = Path(run_dir) / 'status.json'
    status = json.loads(path.read_text()) if path.exists() else {}
    status[name] = entry
    path.write_text(json.dumps(status, indent=2))


def _read_status(run_dir):
    path = Path(run_dir) / 'status.json'
    return json.loads(path.read_text()) if path.exists() else {}


# =============================================================================
# 9. MCMC
# =============================================================================
def run_mcmc(run, cfg, run_dir, resume=False):
    import emcee
    from multiprocessing import get_context

    SETTINGS.update(run_settings(run, cfg))
    model, log_b, as_prior = run['model'], cfg['log_b'], cfg.get('as_prior', 'fixed')
    names = param_names(model, log_b, **pkw(cfg))
    ndim = len(names)
    chain_file = Path(run_dir) / 'chains' / f"chain_{run['name']}.h5"
    log(f"\n=== {run['name']}: modelo {model.upper()}, fs8 = {run['fs8_def']}"
        + (f", k* = {run['k_fs8']} h/Mpc" if run['fs8_def'] == 'k' else '') + ' ===')

    # Compilación de numba y carga de la red ANTES del Pool (los hijos heredan todo).
    get_nn()
    lo_b, hi_b = (np.log10(PRIOR_B[0]), np.log10(PRIOR_B[1])) if log_b else PRIOR_B

    def vec(Om, h, bval):
        d = {'Om': Om, 'h': h, 'log10b': bval, 'b': bval, 'lnAs': AS_PLANCK[0]}
        return [d[n] for n in names]
    mid_b = 0.5 * (lo_b + hi_b)
    log_posterior(np.array(vec(0.3, 0.68, mid_b)))

    backend = emcee.backends.HDFBackend(str(chain_file))
    if resume and chain_file.exists() and backend.iteration > 0:
        log(f'  Retomando la cadena con {backend.iteration} pasos.')
        p0 = backend.get_last_sample()
    else:
        backend.reset(cfg['nwalkers'], ndim)
        fr = [0.2, 0.5, 0.8]   # puntos de arranque repartidos en el prior de b
        starts = [vec(Om, h, lo_b + f * (hi_b - lo_b)) for (Om, h), f in zip([(0.3, 0.68), (0.25, 0.70), (0.2, 0.66)], fr)]
        t0 = time.time()
        best = find_best_fit(starts, maxiter=300 if cfg.get('quick') else 4000)
        log(f'  Punto inicial (Nelder-Mead): {dict(zip(names, np.round(best.x, 4)))}, '
            f'chi2 = {2 * best.fun:.3f} ({time.time() - t0:.1f} s)')
        wd = {'Om': 0.03 * (PRIOR_OM[1] - PRIOR_OM[0]), 'h': 0.03 * (PRIOR_H[1] - PRIOR_H[0]),
              'log10b': 0.15, 'b': 0.03 * (PRIOR_B[1] - PRIOR_B[0]), 'lnAs': AS_PLANCK[1]}
        widths = [wd[n] for n in names]
        rng = np.random.default_rng(cfg['seed'])
        p0 = []
        while len(p0) < cfg['nwalkers']:
            trial = best.x + rng.normal(0.0, widths)
            for i, n in enumerate(names):
                if n in ('log10b', 'b'):
                    # likelihood casi plano en b: los walkers arrancan repartidos en todo el prior
                    trial[i] = rng.uniform(lo_b, hi_b)
            if np.isfinite(log_prior(trial, model, log_b, **pkw(cfg))):
                p0.append(trial)
        p0 = np.array(p0)

    n_left = max(0, cfg['nsteps'] - backend.iteration)
    converged = False
    t_start = time.time()
    with get_context('fork').Pool(max(1, cfg['ncores'])) as pool:
        sampler = emcee.EnsembleSampler(cfg['nwalkers'], ndim, log_posterior, pool=pool, backend=backend,
                                        blobs_dtype=[('sigma8', float), ('chi2', float)])
        old_tau = np.inf
        for _ in sampler.sample(p0, iterations=n_left, progress=True,
                                progress_kwargs={'desc': f"  {run['name']}", 'position': 1, 'leave': False,
                                                 'dynamic_ncols': True}):
            if sampler.iteration % cfg['check_every']:
                continue
            tau = sampler.get_autocorr_time(tol=0)
            converged = bool(np.all(tau * cfg['tau_factor'] < sampler.iteration)
                             and np.all(np.abs(old_tau - tau) / tau < 0.01))
            log(f'  paso {sampler.iteration}: tau = {np.round(tau, 1)}, '
                f'aceptación = {np.mean(sampler.acceptance_fraction):.3f}')
            if converged:
                log(f"  Convergió: N > {cfg['tau_factor']:g} tau y tau estable al 1%.")
                break
            old_tau = tau
    minutes = (time.time() - t_start) / 60
    if not converged:
        log(f"  ATENCIÓN: {run['name']} llegó a {backend.iteration} pasos sin cumplir el criterio de convergencia.")
    log(f'  Tiempo de muestreo: {minutes:.1f} min')
    _update_status(run_dir, run['name'], {'converged': converged, 'iterations': int(backend.iteration),
                                          'minutes': round(minutes, 2)})
    return converged


def load_chain(chain_file, model, log_b, as_prior='fixed', h_fixed=None, b_fixed=None):
    """Lee la cadena y descarta burn-in = 2 tau_max (como máximo la mitad de la cadena). Sin adelgazar."""
    import emcee
    backend = emcee.backends.HDFBackend(str(chain_file), read_only=True)
    tau = backend.get_autocorr_time(tol=0)
    burn = int(min(2 * np.nanmax(tau), backend.iteration // 2))
    chain = backend.get_chain(discard=burn, flat=True)
    logp = backend.get_log_prob(discard=burn, flat=True)
    blobs = backend.get_blobs(discard=burn, flat=True)
    names = param_names(model, log_b, as_prior, h_fixed, b_fixed)
    samples = {n: chain[:, i] for i, n in enumerate(names)}
    samples['sigma8'] = blobs['sigma8']
    samples['chi2'] = blobs['chi2']
    good = np.isfinite(logp) & np.isfinite(samples['sigma8'])
    samples = {k: v[good] for k, v in samples.items()}
    if 'log10b' in samples:
        samples['b'] = 10**samples['log10b']
    info = {'tau': np.round(tau, 2).tolist(), 'burn': burn, 'n_samples': int(good.sum()),
            'n_steps': int(backend.iteration), 'n_walkers': int(backend.shape[0]),
            'acceptance': float(np.mean(backend.accepted / max(1, backend.iteration)))}
    return samples, logp[good], info, backend


# =============================================================================
# 10. ESTADÍSTICAS, CURVAS Y TABLA
# =============================================================================
def summarize(run, cfg, samples, logp):
    SETTINGS.update(run_settings(run, cfg))
    model, log_b = run['model'], cfg['log_b']
    names = param_names(model, log_b, **pkw(cfg))
    x_map = np.array([samples[n][np.argmax(logp)] for n in names])
    best = find_best_fit([x_map], maxiter=300 if cfg.get('quick') else 4000)
    if -best.fun < np.max(logp):          # nunca peor que el mejor punto de la cadena
        best.x, best.fun = x_map, -np.max(logp)
    chi2_bf, s8_bf = chi2_and_derived(best.x)
    dof = N_DATA - len(names)
    bf = dict(zip(names, best.x.tolist()))
    bf['sigma8'] = s8_bf
    if 'log10b' in bf:
        bf['b'] = 10**bf['log10b']
    stats = {'run': run, 'theta_best': best.x.tolist(), 'chi2_min': chi2_bf, 'dof': dof,
             'chi2_red': chi2_bf / dof, 'params': {}}
    for n, v in samples.items():
        if n == 'chi2':
            continue
        p = np.percentile(v, [2.5, 16, 50, 84, 97.5])
        stats['params'][n] = {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'median': float(p[2]),
                              '68': [float(p[1]), float(p[3])], '95': [float(p[0]), float(p[4])],
                              'best_fit': float(bf[n])}
    return stats


def fs8_curves(run, cfg, stats, samples, n_band, rng):
    """f sigma_8(z) del mejor ajuste y percentiles 2.5/16/50/84/97.5 de n_band muestras del posterior."""
    SETTINGS.update(run_settings(run, cfg))
    s = SETTINGS
    names = param_names(run['model'], cfg['log_b'], **pkw(cfg))

    def curve(theta):
        Om, h, b, A_s = unpack(theta, s['model'], s['log_b'], **pkw(s))
        th = theory(Om, h, b, Z_CURVES, model=s['model'], fs8_def=s['fs8_def'], k_fs8=s['k_fs8'], A_s=A_s)
        return None if th is None else th['fs8']

    best = curve(np.array(stats['theta_best']))
    idx = rng.choice(len(samples['Om']), size=min(n_band, len(samples['Om'])), replace=False)
    curves = []
    for i in tqdm(idx, desc=f"  bandas {run['name']}", position=1, leave=False, dynamic_ncols=True):
        c = curve(np.array([samples[n][i] for n in names]))
        if c is not None:
            curves.append(c)
    pct = np.percentile(np.array(curves), [2.5, 16, 50, 84, 97.5], axis=0)
    return best, pct


def _fmt(x, nd=3):
    if x == 0:
        return '0'
    if abs(x) < 10**(-nd + 1) or abs(x) >= 1e4:
        mant, expo = f'{x:.1e}'.split('e')
        return rf'{mant}\times10^{{{int(expo)}}}'
    return f'{x:.{nd}f}'


def run_label_tex(run):
    if run['model'] == 'lcdm':
        return r'$\Lambda$CDM'
    if run['fs8_def'] == 'eff':
        return r'HS ($f\sigma_8^{\rm eff}$)'
    return rf"HS, $k={run['k_fs8']:g}\,h\,{{\rm Mpc}}^{{-1}}$"


def latex_table(stats_list, fname, log_b=False, as_prior='fixed', h_fixed=None, b_fixed=None):
    """Tabla en inglés: intervalos 68/95, media, mejor ajuste y chi2 reducido (requiere \\usepackage{multirow})."""
    cols = [('Om', r'$\Omega_m$')]
    if h_fixed is None:
        cols.append(('h', r'$h$'))
    if b_fixed is None:
        cols.append(('log10b', r'$\log_{10} b$') if log_b else ('b', r'$b$'))
    if as_prior != 'fixed':
        cols.append(('lnAs', r'$\ln(10^{10}A_s)$'))
    cols.append(('sigma8', r'$\sigma_8$'))
    if b_fixed is not None:
        prior_b = rf'$b={_fmt(b_fixed, 1)}$ fixed'
    else:
        lo, hi = np.log10(PRIOR_B)
        prior_b = (rf'flat prior $\log_{{10}}b\in[{lo:g},{hi:g})$' if log_b
                   else rf'flat prior $b\in[{_fmt(PRIOR_B[0], 1)},{_fmt(PRIOR_B[1], 1)})$')
    if h_fixed is not None:
        prior_b += rf', $h={h_fixed:g}$ fixed'
    if as_prior == 'planck':
        prior_b += r', Planck 2018 prior $\ln(10^{10}A_s)=3.044\pm0.014$'
    elif as_prior == 'flat':
        prior_b += r', flat prior on $\ln(10^{10}A_s)$'
    else:
        prior_b += r', $A_s=2\times10^{-9}$ fixed'
    if ERR_SCALE != 1.0:
        prior_b += rf', $f\sigma_8$ errors scaled by {ERR_SCALE:g}'
    if SETTINGS.get('om_gauss'):
        prior_b += rf", Gaussian prior $\Omega_m={SETTINGS['om_gauss'][0]:g}\pm{SETTINGS['om_gauss'][1]:g}$"
    if SETTINGS.get('h_gauss') and h_fixed is None:
        prior_b += rf", Gaussian prior $h={SETTINGS['h_gauss'][0]:g}\pm{SETTINGS['h_gauss'][1]:g}$"
    lines = [r'\begin{table*}[H]', r'    \centering',
             r'    \caption{Constraints on $\Lambda$CDM and on the Hu-Sawicki model from the $f\sigma_8$ data of '
             r'Table~\ref{tab:fsigma8_data}, using $f\sigma_8(z)=f(k_*,z)\,\sigma_8(z)$ for each scale $k_*$ '
             rf'({prior_b}). $\sigma_8$ is a derived parameter.}}',
             r'    \label{tab:mcmc_constraints}', r'    \renewcommand{\arraystretch}{1.2}',
             r'    \setlength{\tabcolsep}{5pt}',
             r'    \resizebox{\textwidth}{!}{%',
             r'    \begin{tabular}{l l ' + 'c ' * (len(cols) + 1) + '}', r'        \hline',
             r'        Model & & ' + ' & '.join(c[1] for c in cols) + r' & $\chi^2_{\rm red}$ \\',
             r'        \hline']
    for st in stats_list:
        P = st['params']

        def cell(n, key):
            if n not in P:
                return ''
            v = P[n][key]
            if isinstance(v, list):
                return f'$[{_fmt(v[0])}, {_fmt(v[1])}]$'
            return f'${_fmt(v)}$'
        rows = [('68\\% CL', '68'), ('95\\% CL', '95'), ('Mean', 'mean'), ('Best fit', 'best_fit')]
        for i, (lab, key) in enumerate(rows):
            first = rf"\multirow{{4}}{{*}}{{{run_label_tex(st['run'])}}}" if i == 0 else ''
            chi = f"${st['chi2_red']:.2f}$" if key == 'best_fit' else ''
            lines.append(f'        {first} & {lab} & ' + ' & '.join(cell(n, key) for n, _ in cols)
                         + f' & {chi} \\\\')
        lines.append(r'        \bottomrule')
    lines += [r'    \end{tabular}}', r'\end{table*}']
    Path(fname).write_text('\n'.join(lines) + '\n')
    return '\n'.join(lines)


# =============================================================================
# 11. FIGURAS RÁPIDAS (las versiones para el paper están en notebooks/MCMC_MG_results.ipynb)
# =============================================================================
LCDM_COLOR = "#464542"                                  # neutro: referencia
MODE_COLORS = ["#d738ec", '#eb6834', "#158194"]          # orden categórico fijo, k creciente
MODE_LS = ['-', '--', ':']                               # codificación secundaria (curvas superpuestas)
PARAM_LABELS = {'Om': r'$\Omega_m$', 'h': r'$h$', 'b': r'$b$', 'log10b': r'$\log_{10} b$',
                'sigma8': r'$\sigma_8$', 'lnAs': r'$\ln(10^{10}A_s)$'}


def run_style(run, runs):
    if run['model'] == 'lcdm':
        return {'color': LCDM_COLOR, 'ls': '-', 'label': r'$\Lambda$CDM'}
    hs_runs = [r for r in runs if r['model'] == 'hs']
    i = [r['name'] for r in hs_runs].index(run['name'])
    lab = r'HS, $f\sigma_8^{\rm eff}$' if run['fs8_def'] == 'eff' else rf"HS, $k={run['k_fs8']:g}\,h\,$Mpc$^{{-1}}$"
    return {'color': MODE_COLORS[i % len(MODE_COLORS)], 'ls': MODE_LS[i % len(MODE_LS)], 'label': lab}


def _setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                         'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True})
    return plt


def _savefig(fig, fname, dpi=200):
    """PNG siempre; PDF si el backend está disponible (requiere fontTools)."""
    fig.savefig(f'{fname}.png', dpi=dpi, bbox_inches='tight')
    try:
        fig.savefig(f'{fname}.pdf', bbox_inches='tight')
    except (ModuleNotFoundError, ImportError):
        pass


def _levels_2d(H, fracs=(0.95, 0.68)):
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat)
    cum /= cum[-1]
    return [flat[min(np.searchsorted(cum, f), flat.size - 1)] for f in fracs]


def _tint(col, a):
    """Color opaco equivalente a `col` con opacidad a sobre fondo blanco."""
    from matplotlib.colors import to_rgb
    return tuple(1 - a * (1 - c) for c in to_rgb(col))


def triangle_plot(sets, params, fname, ranges, ref=None, ref_label='Planck 2018'):
    """sets: lista de (muestras, color, etiqueta, estilo de línea). Contornos 68/95% con relleno opaco apilado:
    el primer set queda atrás y el último adelante; las líneas de todos van encima."""
    plt = _setup_mpl()
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    n = len(params)
    fig, axes = plt.subplots(n, n, figsize=(2.3 * n, 2.3 * n))
    # rangos ajustados a las muestras que se grafican (percentiles 0.1-99.9 + 8%), recortados al prior
    clip, ranges = dict(ranges), {}
    for p in params:
        allv = np.concatenate([s[p] for s, _, _, _ in sets if p in s])
        lo, hi = np.percentile(allv, [0.1, 99.9])
        lo, hi = lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)
        if p in clip:
            lo, hi = max(lo, clip[p][0]), min(hi, clip[p][1])
        ranges[p] = (lo, hi)
    for i, pi in enumerate(params):
        for j, pj in enumerate(params):
            ax = axes[i, j]
            if j > i:
                ax.axis('off')
                continue
            for z, (s, col, _, ls) in enumerate(sets):
                if pi not in s or pj not in s:
                    continue
                if i == j:
                    hist, edges = np.histogram(s[pi], bins=200, range=ranges[pi], density=True)
                    hist = gaussian_filter1d(hist, max(0.5, 0.2 * np.std(s[pi]) / (edges[1] - edges[0])), mode='nearest')
                    ax.plot(0.5 * (edges[1:] + edges[:-1]), hist / hist.max(), color=col, lw=1.4, ls=ls)
                else:
                    H2, xe, ye = np.histogram2d(s[pj], s[pi], bins=60, range=[ranges[pj], ranges[pi]])
                    sig = (max(0.5, 0.3 * np.std(s[pi]) / (ye[1] - ye[0])), max(0.5, 0.3 * np.std(s[pj]) / (xe[1] - xe[0])))
                    H2 = gaussian_filter(H2.T, sig, mode='nearest')
                    lv = _levels_2d(H2)
                    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
                    # rellenos opacos apilados en el orden de `sets` (el primero queda atrás, el último adelante)
                    # y todas las líneas de contorno por encima de todos los rellenos, para que se vean todas
                    ax.contourf(xc, yc, H2, levels=[lv[0], lv[1], H2.max() * 1.01],
                                colors=[_tint(col, 0.22), _tint(col, 0.50)], zorder=1 + z)
                    ax.contour(xc, yc, H2, levels=[lv[0], lv[1]], colors=[col], linewidths=[0.9, 1.3],
                               linestyles=[ls, ls], zorder=20 + z)
            if i == j:
                ax.set_ylim(0, 1.08)
                ax.set_yticks([])
            else:
                ax.set_ylim(ranges[pi])
            if ref:
                if pj in ref:
                    ax.axvline(ref[pj], color='k', ls=':', lw=0.7, zorder=30)
                if i != j and pi in ref:
                    ax.axhline(ref[pi], color='k', ls=':', lw=0.7, zorder=30)
            ax.set_xlim(ranges[pj])
            ax.xaxis.set_major_locator(MaxNLocator(4, prune='both'))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(4, prune='both'))
            if i == n - 1:
                ax.set_xlabel(PARAM_LABELS[pj], fontsize=14)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(PARAM_LABELS[pi], fontsize=14)
            elif i != j:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=9)
    handles = [Line2D([], [], color=col, lw=2, ls=ls, label=lab) for _, col, lab, ls in sets]
    if ref:
        handles.append(Line2D([], [], color='k', ls=':', lw=0.8, label=ref_label))
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.97, 0.97), fontsize=12, frameon=False)
    fig.subplots_adjust(hspace=0.06, wspace=0.06)
    _savefig(fig, fname)
    plt.close(fig)


def fs8_plot(curves, runs, fname):
    plt = _setup_mpl()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for run in runs:
        if run['name'] not in curves:
            continue
        st = run_style(run, runs)
        ax.plot(Z_CURVES, curves[run['name']]['best'], color=st['color'], ls=st['ls'],
                lw=2.6 if run['model'] == 'lcdm' else 1.8, label=st['label'], zorder=2 if run['model'] == 'lcdm' else 3)
    ax.errorbar(Z_DATA, FS8_DATA, yerr=ERR_DATA * ERR_SCALE, fmt='o', color='#2b2b2b', ms=4, capsize=2, lw=1,
                label='Data' if ERR_SCALE == 1 else f'Data (errors $\\times${ERR_SCALE:g})', zorder=5)
    ax.set_xlabel(r'$z$', fontsize=15)
    ax.set_ylabel(r'$f\sigma_8$', fontsize=15)
    ax.set_xlim(-0.02, Z_CURVES[-1])
    ax.set_ylim(0.2, 0.7)
    ax.legend(fontsize=11, frameon=False, loc='lower right')
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    zt = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    top.set_xticks(zt)
    top.set_xticklabels([f'{1 / (1 + z):.2f}' for z in zt])
    top.set_xlabel(r'$a$', fontsize=15)
    _savefig(fig, fname)
    plt.close(fig)


def params_vs_k_plot(stats_by_name, runs, fname, bname='b'):
    """Mediana e intervalos 68/95% de cada parámetro en función del modo k*; LCDM como banda horizontal."""
    plt = _setup_mpl()
    hs = [r for r in runs if r['model'] == 'hs' and r['fs8_def'] == 'k' and r['name'] in stats_by_name]
    if not hs:
        return
    lcdm = stats_by_name.get('lcdm')
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
    for ax, p in zip(axes.flat, ['Om', 'sigma8', bname, 'chi2']):
        if lcdm is not None:
            if p == 'chi2':
                ax.axhline(lcdm['chi2_min'], color=LCDM_COLOR, ls='--', lw=1.2, label=r'$\Lambda$CDM')
            elif p in lcdm['params']:
                q = lcdm['params'][p]
                ax.axhspan(*q['68'], color=LCDM_COLOR, alpha=0.18, lw=0)
                ax.axhline(q['median'], color=LCDM_COLOR, ls='--', lw=1.2, label=r'$\Lambda$CDM')
        for r in hs:
            st, c = stats_by_name[r['name']], run_style(r, runs)['color']
            k = r['k_fs8']
            if p == 'chi2':
                ax.plot(k, st['chi2_min'], 'o', color=c, ms=7)
                continue
            if p not in st['params']:
                continue
            q = st['params'][p]
            ax.errorbar(k, q['median'], yerr=[[q['median'] - q['95'][0]], [q['95'][1] - q['median']]],
                        fmt='none', ecolor=c, elinewidth=1, capsize=3)
            ax.errorbar(k, q['median'], yerr=[[q['median'] - q['68'][0]], [q['68'][1] - q['median']]],
                        fmt='o', color=c, ms=7, elinewidth=2.5, capsize=0)
            ax.plot(k, q['best_fit'], 'x', color='k', ms=6)
        ax.set_ylabel(PARAM_LABELS.get(p, r'$\chi^2_{\rm min}$'), fontsize=14)
        ax.set_xscale('log')
        ax.set_xticks([r['k_fs8'] for r in hs])
        ax.set_xticklabels([f"{r['k_fs8']:g}" for r in hs])
        ax.minorticks_off()
    for ax in axes[1]:
        ax.set_xlabel(r'$k_*\ [h\,\mathrm{Mpc}^{-1}]$', fontsize=14)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=LCDM_COLOR, ls='--', label=r'$\Lambda$CDM (median, 68% band)'),
               Line2D([], [], color='0.3', marker='o', ls='-', lw=2.5, label='HS median, 68% / 95%'),
               Line2D([], [], color='k', marker='x', ls='none', label='Best fit')]
    axes[0, 0].legend(handles=handles, frameon=False, fontsize=9, loc='center right')
    fig.tight_layout()
    _savefig(fig, fname)
    plt.close(fig)


def trace_plot(backend, names, fname):
    plt = _setup_mpl()
    chain = backend.get_chain()
    fig, axes = plt.subplots(len(names), 1, figsize=(8, 2.0 * len(names)), sharex=True)
    axes = np.atleast_1d(axes)          # con un solo parámetro libre subplots devuelve un Axes, no un array
    for i, n in enumerate(names):
        axes[i].plot(chain[:, :, i], color='k', alpha=0.25, lw=0.5)
        axes[i].set_ylabel(PARAM_LABELS[n], fontsize=13)
    axes[-1].set_xlabel('step', fontsize=13)
    fig.tight_layout()
    fig.savefig(f'{fname}.png', dpi=120)
    plt.close(fig)


# =============================================================================
# 12. POST-PROCESAMIENTO
# =============================================================================
def postprocess(run_dir):
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    cfg, runs = config['settings'], config['runs']
    set_err_scale(cfg.get('err_scale', 1.0))
    if 'b' in config.get('priors', {}):
        set_b_range(*config['priors']['b'])
    SETTINGS.update({'om_gauss': cfg.get('om_gauss'), 'h_gauss': cfg.get('h_gauss')})
    for sub in SUBDIRS:
        (run_dir / sub).mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    n_band = 20 if cfg.get('quick') else N_BAND
    stats_by_name, samples_by_name, curves = {}, {}, {}
    for run in tqdm(runs, desc='Post-procesamiento', position=0, dynamic_ncols=True):
        chain_file = run_dir / 'chains' / f"chain_{run['name']}.h5"
        if not chain_file.exists():
            log(f"  {run['name']}: no hay cadena, se omite.")
            continue
        samples, logp, info, backend = load_chain(chain_file, run['model'], cfg['log_b'], **pkw(cfg))
        if info['n_samples'] < 20:
            log(f"  {run['name']}: muy pocas muestras ({info['n_samples']}), se omite.")
            continue
        st = summarize(run, cfg, samples, logp)
        st['chain'] = info
        st['converged'] = _read_status(run_dir).get(run['name'], {}).get('converged')
        best, pct = fs8_curves(run, cfg, st, samples, n_band, rng)
        curves[run['name']] = {'best': best, 'pct': pct}
        stats_by_name[run['name']], samples_by_name[run['name']] = st, samples
        np.savez(run_dir / 'samples' / f"samples_{run['name']}.npz", **samples, logp=logp)
        with open(run_dir / 'stats' / f"stats_{run['name']}.json", 'w') as fh:
            json.dump(st, fh, indent=2)
        trace_plot(backend, param_names(run['model'], cfg['log_b'], **pkw(cfg)),
                   run_dir / 'figures' / f"chains_{run['name']}")
        log(f"\n--- {run['name']}: chi2_min = {st['chi2_min']:.3f}, chi2_red = {st['chi2_red']:.3f}, "
            f"tau = {info['tau']}, burn-in = {info['burn']}, N = {info['n_samples']}, convergió = {st['converged']}")
        for n, v in st['params'].items():
            log(f"   {n:7s} mediana = {v['median']:.4g}  68% = [{v['68'][0]:.4g}, {v['68'][1]:.4g}]  "
                f"95% = [{v['95'][0]:.4g}, {v['95'][1]:.4g}]  mejor ajuste = {v['best_fit']:.4g}")
    if not stats_by_name:
        log('No hay cadenas para post-procesar.')
        return
    with open(run_dir / 'stats' / 'summary.json', 'w') as fh:
        json.dump({'runs': [r for r in runs if r['name'] in stats_by_name], 'stats': stats_by_name}, fh, indent=2)
    np.savez(run_dir / 'curves' / 'fs8_curves.npz', z=Z_CURVES,
             names=np.array(list(curves)), **{f'{k}_best': v['best'] for k, v in curves.items()},
             **{f'{k}_pct': v['pct'] for k, v in curves.items()}, pct_levels=np.array([2.5, 16, 50, 84, 97.5]))
    latex_table([stats_by_name[r['name']] for r in runs if r['name'] in stats_by_name],
                run_dir / 'tables' / 'constraints.tex', log_b=cfg['log_b'], **pkw(cfg))

    present = [r for r in runs if r['name'] in stats_by_name]
    bname = 'log10b' if cfg['log_b'] else 'b'
    # parámetros libres de alguna corrida (en el orden de param_names) + sigma_8 derivado
    params = []
    for r in present:
        for n in param_names(r['model'], cfg['log_b'], **pkw(cfg)):
            if n not in params:
                params.append(n)
    params.append('sigma8')
    ranges = {'Om': PRIOR_OM, 'h': PRIOR_H, 'log10b': tuple(np.log10(PRIOR_B)), 'b': (0.0, PRIOR_B[1])}
    sets = [(samples_by_name[r['name']], run_style(r, present)['color'], run_style(r, present)['label'],
             run_style(r, present)['ls']) for r in present]
    # dos triángulos: con LCDM de referencia y solo con los modos HS (rangos más ajustados)
    triangle_plot(sets, params, run_dir / 'figures' / 'triangle_with_lcdm', ranges, ref=PLANCK18)
    sets_hs = [st for st, r in zip(sets, present) if r['model'] == 'hs']
    if sets_hs:
        params_hs = [n for n in params if any(n in st[0] for st in sets_hs)]
        triangle_plot(sets_hs, params_hs, run_dir / 'figures' / 'triangle_hs', ranges, ref=PLANCK18)
    fs8_plot(curves, present, run_dir / 'figures' / 'fs8_bestfit')
    third = bname if (cfg.get('b_fixed') is None) else ('lnAs' if cfg.get('as_prior', 'fixed') != 'fixed' else 'h')
    params_vs_k_plot(stats_by_name, present, run_dir / 'figures' / 'params_vs_k', bname=third)
    log(f'\nResultados en {run_dir}')


# =============================================================================
# 13. TESTS / VALIDACIÓN
# =============================================================================
def run_tests():
    print('1) Red en numpy vs torch')
    nn_ = get_nn()
    import torch
    kh = np.geomspace(0.01, 0.2, 7)
    X = np.column_stack([np.full_like(kh, A_INI), kh, np.full_like(kh, 0.68), np.full_like(kh, 0.3)])
    with torch.no_grad():
        yt = nn_.scaler_y.inverse_transform(
            nn_.torch_model(torch.tensor(nn_.scaler_X.transform(X), dtype=torch.float32)).numpy())
    d, dp = nn_(A_INI, kh, 0.68, 0.3)
    print(f'   max |dif rel| delta = {np.max(np.abs(d / yt[:, 0] - 1)):.1e}, '
          f"delta' = {np.max(np.abs(dp / yt[:, 1] - 1)):.1e}")

    print('2) sigma_8(z=0) en LCDM vs CLASS (valores guardados en la grilla de entrenamiento)')
    grid_csv = REPO / 'outputs/grids/grid_z_approx_32_training_data_v3/grilla_results_grid_z_approx_32_training_data_v3.csv'
    if grid_csv.exists():
        import pandas as pd
        cs = pd.read_csv(grid_csv, usecols=['Omega_m', 'h', 'sigma8']).drop_duplicates(['Omega_m', 'h'])
        cs = cs[(cs.Omega_m > PRIOR_OM[0]) & (cs.Omega_m < PRIOR_OM[1]) & (cs.h > PRIOR_H[0]) & (cs.h < PRIOR_H[1])]
        diffs = []
        for Om, h, s8c in cs.sample(15, random_state=0).itertuples(index=False):
            s8 = theory(Om, h, 0.0, [0.0], model='lcdm')['sigma8_0']
            diffs.append(100 * (s8 / s8c - 1))
        print(f'   15 cosmologías: diferencia máxima {np.max(np.abs(diffs)):.2f}%, media {np.mean(np.abs(diffs)):.2f}%')
    else:
        print('   (no se encontró la grilla, se omite)')

    print('3) delta(k,a) HS: integrador numba vs DeltaSolver (solve_ivp) con las mismas CI')
    from scipy.integrate import solve_ivp
    Om, h, b = 0.3, 0.68, 0.1
    Or = OMEGA_R_H2 / h**2
    bg = background_hs(Om, h, b)
    kk = np.array([0.02, 0.1, 0.3])
    a_out = np.array([A_INI, 0.3, 0.6, 1.0])
    y0 = np.concatenate([np.full(3, -100.0), np.full(3, -100.0 / A_INI)])
    lam = 3 * (h * 100)**2 * (1 - Om - Or) / C_KMS**2
    Y, _ = _integrate_pert(y0, A_INI, a_out, kk**2, Om, Or, 1 - Om - Or, lam, b, True, Z_MG_ON, _ZG[0], _DZG,
                           bg['H'], bg['dHdz'], bg['r'], RTOL_PERT, ATOL_PERT)
    for i, k in enumerate(kk):
        ds = DeltaSolver(Om_m_0=Om, Om_r_0=Or, b=b, h=h, k=k, z_ini_HS=Z_MG_ON)  # HS desde A_INI
        Hn, Hpn, rn = ds.H_HS()
        sol = solve_ivp(lambda a, y: ds.delta_mg(a, y, Hn, Hpn, rn), [A_INI, 1], [-100.0, -100.0 / A_INI],
                        t_eval=a_out, rtol=1e-10, atol=1e-12)
        print(f'   k={k} 1/Mpc: max |dif rel| delta = {np.max(np.abs(Y[:, i] / sol.y[0] - 1)):.1e}')

    print('4) f(k,z): LCDM independiente de k y HS dependiente de k (Om=0.3, h=0.68)')
    zz = np.array([0.0, 0.5, 1.0])
    for model, b in [('lcdm', 0.0), ('hs', 1e-3), ('hs', 0.1)]:
        rows = {k: theory(0.3, 0.68, b, zz, model=model, fs8_def='k', k_fs8=k)['fs8'] for k in DEFAULT_MODES}
        txt = '  '.join(f"k={k:g}: {np.round(v, 4)}" for k, v in rows.items())
        print(f'   {model} b={b:g}: f sigma8(z=0,0.5,1) -> {txt}')

    print('5) Tiempo por evaluación del likelihood (fs8 = f(k*) sigma8, k* = 0.12)')
    for bb in [1e-5, 1e-3, 1e-1, 1.0]:
        st = {'model': 'hs', 'log_b': False, 'as_prior': 'fixed', 'fs8_def': 'k', 'k_fs8': 0.12, 'ap': 'divide'}
        chi2_and_derived(np.array([0.3, 0.68, bb]), st)
        t0 = time.time()
        for _ in range(5):
            c2, s8 = chi2_and_derived(np.array([0.3, 0.68, bb]), st)
        print(f'   b={bb:g}: {(time.time() - t0) / 5 * 1e3:.1f} ms  (chi2 = {c2:.3f}, sigma8 = {s8:.4f})')

    print('7) Fondo LCDM para b < B_BG_SWITCH: continuidad y costo')
    st = {'model': 'hs', 'log_b': False, 'as_prior': 'fixed', 'fs8_def': 'k', 'k_fs8': 0.2, 'ap': 'divide'}
    zz = np.array([0.0, 0.5, 1.0])
    full = theory(0.3, 0.68, B_BG_SWITCH * 1.0001, zz, fs8_def='k', k_fs8=0.2)['fs8']
    approx = theory(0.3, 0.68, B_BG_SWITCH * 0.9999, zz, fs8_def='k', k_fs8=0.2)['fs8']
    print(f'   salto en f sigma8 al cruzar b = {B_BG_SWITCH:g}: {np.max(np.abs(approx / full - 1)):.1e} (relativo)')
    for bb in [1e-7, 1e-6]:
        t0 = time.time()
        c2, s8 = chi2_and_derived(np.array([0.3, 0.68, bb]), st)
        print(f'   b={bb:g}: {(time.time() - t0) * 1e3:.1f} ms, chi2 = {c2:.3f}, sigma8 = {s8:.4f}, '
              f'G_eff-1 en k=0.2 ~ fs8/fs8_LCDM-1 = '
              f"{theory(0.3, 0.68, bb, [0.0], k_fs8=0.2)['fs8'][0] / theory(0.3, 0.68, 0, [0.0], model='lcdm', k_fs8=0.2)['fs8'][0] - 1:.1e}")
    print('8) A_s libre: sigma8 escala como sqrt(A_s)')
    s_a = theory(0.3, 0.68, 0.0, [0.0], model='lcdm', A_s=2e-9)['sigma8_0']
    s_b = theory(0.3, 0.68, 0.0, [0.0], model='lcdm', A_s=1e-10 * np.exp(AS_PLANCK[0]))['sigma8_0']
    print(f'   sigma8(A_s=2e-9) = {s_a:.4f}, sigma8(Planck A_s) = {s_b:.4f}, cociente = {s_b / s_a:.4f} '
          f'(esperado {np.sqrt(1e-10 * np.exp(AS_PLANCK[0]) / 2e-9):.4f})')
    print('6) Factor fiducial q(z_i) para (Om, h, b) = (0.3, 0.68, 0.1): '
          f'min {ap_factor(0.3, 0.68, background_hs(0.3, 0.68, 0.1)).min():.4f}, '
          f'max {ap_factor(0.3, 0.68, background_hs(0.3, 0.68, 0.1)).max():.4f}')


# =============================================================================
# 14. MAIN
# =============================================================================
def main():
    global _LOG_PATH
    parser = argparse.ArgumentParser(description='MCMC de (Omega_m, h, b) de Hu-Sawicki con datos de f sigma_8.')
    parser.add_argument('--root', type=str, default=str(REPO / 'outputs' / 'mcmc'), help='carpeta base de las corridas vN')
    parser.add_argument('--modes', type=float, nargs='+', default=list(DEFAULT_MODES), help='modos k* [h/Mpc]')
    parser.add_argument('--no-lcdm', action='store_true', help='no correr LCDM')
    parser.add_argument('--fs8-def', choices=['k', 'eff'], default='k',
                        help="'k': f(k*,z) sigma8(z) para cada modo; 'eff': d sigma8 / d ln a")
    parser.add_argument('--b-prior', choices=['log', 'uniform'], default='log',
                        help=f'prior en b dentro de [{PRIOR_B[0]:g}, {PRIOR_B[1]:g}): uniforme en log10(b) (defecto) o en b')
    parser.add_argument('--b-fixed', type=float, default=None, metavar='B',
                        help='fija b en este valor (p. ej. 1e-4) en las corridas HS en vez de muestrearlo')
    parser.add_argument('--h-fixed', type=float, default=H_FIXED_DEFAULT, metavar='H',
                        help=f'valor fijo de h (defecto {H_FIXED_DEFAULT})')
    parser.add_argument('--h-free', action='store_true', help=f'muestrear h en {PRIOR_H} en vez de fijarlo')
    parser.add_argument('--as-prior', choices=['planck', 'flat', 'fixed'], default='planck',
                        help='ln(10^10 A_s): gaussiano de Planck 2018 (defecto), plano en '
                             f'{PRIOR_LNAS}, o A_s fijo en {A_S:g}')
    parser.add_argument('--ap', choices=['divide', 'multiply', 'none'], default='divide',
                        help='corrección fiducial: teoría/q (K&P 2018), teoría*q (MCMC_num.py) o ninguna')
    parser.add_argument('--nwalkers', type=int, default=40)
    parser.add_argument('--nsteps', type=int, default=20000, help='máximo de pasos por walker')
    parser.add_argument('--check-every', type=int, default=200, help='cada cuántos pasos se mide tau')
    parser.add_argument('--tau-factor', type=float, default=50.0, help='convergencia: N > factor * tau')
    parser.add_argument('--ncores', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default=None, metavar='vN', help='retoma las cadenas de esa corrida')
    parser.add_argument('--plots-only', type=str, nargs='?', const='latest', default=None, metavar='vN',
                        help='rehace estadísticas, curvas, tabla y figuras (por defecto la última vN)')
    parser.add_argument('--b-min', type=float, default=None, help=f'límite inferior de b (defecto {PRIOR_B[0]:g})')
    parser.add_argument('--b-max', type=float, default=None, help=f'límite superior de b (defecto {PRIOR_B[1]:g})')
    parser.add_argument('--om-prior', choices=['flat', 'planck'], default='flat',
                        help=f'flat: solo el plano en {PRIOR_OM}; planck: además gaussiano {OM_PLANCK[0]} +- {OM_PLANCK[1]}')
    parser.add_argument('--h-prior', choices=['flat', 'planck'], default='flat',
                        help=f'(con --h-free) flat: plano en {PRIOR_H}; planck: además gaussiano {H_PLANCK[0]} +- {H_PLANCK[1]}')
    parser.add_argument('--err-scale', type=float, default=1.0,
                        help='multiplica todos los errores de f sigma_8 (0.1 = un orden de magnitud menos)')
    parser.add_argument('--label', type=str, default='', help='etiqueta libre que se guarda en config.json')
    parser.add_argument('--skip-post', action='store_true', help='solo corre las cadenas (post-procesar luego con --plots-only)')
    parser.add_argument('--quick', action='store_true', help='prueba del pipeline con cadenas cortas en ROOT/quick_test')
    parser.add_argument('--test', action='store_true', help='validaciones numéricas y tiempos')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    if args.test:
        run_tests()
        return
    if args.plots_only:
        run_dir = resolve_run_dir(root, args.plots_only)
        _LOG_PATH = run_dir / 'log.txt'
        postprocess(run_dir)
        return

    if args.resume:
        run_dir = resolve_run_dir(root, args.resume)
        config = read_config(run_dir)
        cfg, runs = config['settings'], config['runs']
        cfg['ncores'] = args.ncores
        set_err_scale(cfg.get('err_scale', 1.0))
        set_b_range(*config['priors']['b'])
        _LOG_PATH = run_dir / 'log.txt'
        log(f'\n##### Retomando {run_dir} ({datetime.now().isoformat(timespec="seconds")}) #####')
    else:
        cfg = {'fs8_def': args.fs8_def, 'modes': sorted(args.modes), 'include_lcdm': not args.no_lcdm,
               'log_b': args.b_prior == 'log', 'as_prior': args.as_prior,
               'h_fixed': None if args.h_free else args.h_fixed, 'b_fixed': args.b_fixed, 'ap': args.ap, 'nwalkers': args.nwalkers, 'nsteps': args.nsteps,
               'check_every': args.check_every, 'tau_factor': args.tau_factor, 'seed': args.seed,
               'ncores': args.ncores, 'quick': args.quick, 'err_scale': args.err_scale, 'label': args.label}
        set_err_scale(args.err_scale)
        set_b_range(args.b_min if args.b_min is not None else PRIOR_B[0],
                    args.b_max if args.b_max is not None else PRIOR_B[1])
        cfg['om_gauss'] = list(OM_PLANCK) if args.om_prior == 'planck' else None
        cfg['h_gauss'] = list(H_PLANCK) if (args.h_prior == 'planck' and args.h_free) else None
        if args.quick:
            cfg.update({'nwalkers': 12, 'nsteps': 60, 'check_every': 30})
            run_dir = root / 'quick_test'
            shutil.rmtree(run_dir, ignore_errors=True)
            for sub in SUBDIRS:
                (run_dir / sub).mkdir(parents=True, exist_ok=True)
        else:
            run_dir = new_version_dir(root)
        runs = make_runs(cfg['fs8_def'], cfg['modes'], cfg['include_lcdm'])
        write_config(run_dir, cfg, runs)
        _LOG_PATH = run_dir / 'log.txt'
        log(f'##### Corrida {run_dir.name} ({datetime.now().isoformat(timespec="seconds")}) #####')
        log('Corridas: ' + ', '.join(r['name'] for r in runs))

    status = _read_status(run_dir)
    todo = [r for r in runs if not (args.resume and status.get(r['name'], {}).get('converged'))]
    for run in tqdm(todo, desc='Corridas MCMC', position=0, dynamic_ncols=True):
        run_mcmc(run, cfg, run_dir, resume=bool(args.resume))
    if args.skip_post:
        log(f'Cadenas listas en {run_dir}. Post-procesar con --plots-only {run_dir.name}')
        return
    postprocess(run_dir)


if __name__ == '__main__':
    main()
