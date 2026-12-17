# -*- coding: utf-8 -*-
"""
like_cc.py
==========

Likelihood de cronómetros cósmicos (CC): H(z) medido con la edad diferencial de galaxias pasivas
(H = -1/(1+z) dz/dt). 30 puntos, covarianza diagonal:

    chi2_CC = sum_i [H_obs(z_i) - H_th(z_i)]^2 / sigma_i^2

Pensado como bloque de una likelihood conjunta (fsigma8 + CC + Pantheon+): todas las funciones aceptan
un fondo ya calculado (`bg`, la salida de MCMC_MG_pedro.background_hs) para no integrar el fondo de
Hu-Sawicki más de una vez por punto del MCMC.

Convención de H0 (la misma que en MCMC_MG_pedro.py y en el código de M. Leizerovich, fR-MCMC):
    H_th(z) = 100 h E(z),  con E(z) = H(z)/H0 del sistema de De la Cruz-Dombriz.
En HS, E(0) != 1 para b grande (E(0) ~ 0.963 para b = 1), así que el H0 "físico" es 100 h E(0);
se guarda como parámetro derivado.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import MCMC_MG_pedro as M  # noqa: E402  (fondo HS en numba, constantes)

# z, H [km/s/Mpc], sigma_H, referencia (numeración de la tabla del paper de referencia)
CC_TABLE = [
    (0.09,   69.0,  12.0, '[49] Simon et al. 2005'),
    (0.17,   83.0,   8.0, '[49] Simon et al. 2005'),
    (0.27,   77.0,  14.0, '[49] Simon et al. 2005'),
    (0.4,    95.0,  17.0, '[49] Simon et al. 2005'),
    (0.9,   117.0,  23.0, '[49] Simon et al. 2005'),
    (1.3,   168.0,  17.0, '[49] Simon et al. 2005'),
    (1.43,  177.0,  18.0, '[49] Simon et al. 2005'),
    (1.53,  140.0,  14.0, '[49] Simon et al. 2005'),
    (1.75,  202.0,  40.0, '[49] Simon et al. 2005'),
    (0.48,   97.0,  62.0, '[50] Stern et al. 2010'),
    (0.88,   90.0,  40.0, '[50] Stern et al. 2010'),
    (0.1791, 75.0,   4.0, '[51] Moresco et al. 2012'),
    (0.1993, 75.0,   5.0, '[51] Moresco et al. 2012'),
    (0.3519, 83.0,  14.0, '[51] Moresco et al. 2012'),
    (0.5929, 104.0, 13.0, '[51] Moresco et al. 2012'),
    (0.6797, 92.0,   8.0, '[51] Moresco et al. 2012'),
    (0.7812, 105.0, 12.0, '[51] Moresco et al. 2012'),
    (0.8754, 125.0, 17.0, '[51] Moresco et al. 2012'),
    (1.037,  154.0, 20.0, '[51] Moresco et al. 2012'),
    (0.07,   69.0,  19.6, '[52] Zhang et al. 2014'),
    (0.12,   68.6,  26.2, '[52] Zhang et al. 2014'),
    (0.2,    72.9,  29.6, '[52] Zhang et al. 2014'),
    (0.28,   88.8,  36.6, '[52] Zhang et al. 2014'),
    (1.363, 160.0,  33.6, '[53] Moresco 2015'),
    (1.965, 186.5,  50.4, '[53] Moresco 2015'),
    (0.3802, 83.0,  13.5, '[54] Moresco et al. 2016'),
    (0.4004, 77.0,  10.2, '[54] Moresco et al. 2016'),
    (0.4247, 87.1,  11.2, '[54] Moresco et al. 2016'),
    (0.4497, 92.8,  12.9, '[54] Moresco et al. 2016'),
    (0.4783, 80.9,   9.0, '[54] Moresco et al. 2016'),
]
Z_CC = np.array([r[0] for r in CC_TABLE])
H_CC = np.array([r[1] for r in CC_TABLE])
ERR_CC = np.array([r[2] for r in CC_TABLE])
REF_CC = [r[3] for r in CC_TABLE]
N_CC = len(Z_CC)


def E_model(z, Om, h, b, model='hs', bg=None):
    """E(z) = H(z)/H0. LCDM: analítico con radiación (Omega_r h^2 = 4.18e-5, igual que en el código de fsigma8).
    HS: interpolación del fondo de MCMC_MG_pedro.background_hs (grilla z in [0, 20], dz = 1e-3).
    Devuelve None si la integración del fondo falla."""
    z = np.asarray(z, dtype=float)
    if model == 'lcdm':
        Or = M.OMEGA_R_H2 / h**2
        zp = 1.0 + z
        return np.sqrt(Or * zp**4 + Om * zp**3 + 1.0 - Om - Or)
    if bg is None:
        bg = M.background_hs(Om, h, b)
        if bg is None:
            return None
    return np.interp(z, M._ZG[::-1], bg['H'][::-1])


def H_model(z, Om, h, b, model='hs', bg=None):
    """H(z) en km/s/Mpc."""
    E = E_model(z, Om, h, b, model, bg)
    return None if E is None else 100.0 * h * E


def H0_physical(Om, h, b, model='hs', bg=None):
    """H(z=0) del modelo en km/s/Mpc (en HS difiere de 100 h cuando b es grande)."""
    H0 = H_model(0.0, Om, h, b, model, bg)
    return np.nan if H0 is None else float(H0)


def chi2_cc(Om, h, b, model='hs', bg=None):
    """chi^2 de los 30 cronómetros (covarianza diagonal)."""
    H = H_model(Z_CC, Om, h, b, model, bg)
    if H is None or not np.all(np.isfinite(H)):
        return np.inf
    return float(np.sum(((H_CC - H) / ERR_CC)**2))


if __name__ == '__main__':
    # Este archivo es un módulo (datos + chi^2). Correrlo solo muestra un resumen y un chequeo rápido.
    # El MCMC con cronómetros se corre con:  python scripts/MCMC_CC_pedro.py
    import argparse
    ap = argparse.ArgumentParser(description='Módulo de la likelihood de cronómetros cósmicos. '
                                             'Para correr el MCMC usá: python scripts/MCMC_CC_pedro.py')
    ap.add_argument('--test', action='store_true', help='chi^2 y H0 físico para algunas cosmologías')
    args = ap.parse_args()
    print('like_cc.py es un módulo de likelihood; el MCMC se corre con: python scripts/MCMC_CC_pedro.py\n')
    print(f'{N_CC} cronómetros, z en [{Z_CC.min()}, {Z_CC.max()}]')
    for z, H, e, ref in CC_TABLE:
        print(f'  z = {z:<7g} H = {H:6.1f} +- {e:5.1f}   {ref}')
    if args.test:
        print('\nchi^2 para Omega_m = 0.3, h = 0.68:')
        for model, b in [('lcdm', 0.0), ('hs', 1e-6), ('hs', 1e-3), ('hs', 0.1), ('hs', 1.0)]:
            print(f'  {model:4s} b = {b:<6g}: chi2 = {chi2_cc(0.3, 0.68, b, model):.3f}, '
                  f'H0 físico = {H0_physical(0.3, 0.68, b, model):.3f}')
