# -*- coding: utf-8 -*-
"""
distances.py
============

Distancias cosmológicas (universo plano) a partir del fondo de MCMC_MG_pedro.py, con las definiciones de
Leizerovich, Kraiselburd, Landau & Scóccola 2022 (arXiv:2112.01492, secciones III.B y III.C):

    D_M(z) = c int_0^z dz'/H(z')                    distancia comóvil transversal
    D_A(z) = D_M(z) / (1 + z)                        distancia angular
    D_L(z) = (1 + z) D_M(z)                          distancia luminosidad (en SN: (1 + z_HEL) D_M(z_HD))
    D_H(z) = c / H(z)                                distancia de Hubble
    D_V(z) = [ (1+z)^2 D_A(z)^2 c z / H(z) ]^(1/3) = [ D_M(z)^2 c z / H(z) ]^(1/3)

H(z) = 100 h E(z) [km/s/Mpc] con E(z) del fondo (LCDM analítico con radiación o HS integrado en numba);
todas las distancias en Mpc. Todas las funciones aceptan `bg` (salida de background_hs) para reutilizar
un fondo ya calculado.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import MCMC_MG_pedro as M  # noqa: E402

C_KMS = M.C_KMS
_Z_ASC = M._ZG[::-1].copy()          # grilla creciente z in [0, 20], dz = 1e-3


def E_grid(Om, h, b, model='hs', bg=None):
    """E(z) en la grilla creciente _Z_ASC, o None si falla el fondo HS."""
    if model == 'lcdm':
        Or = M.OMEGA_R_H2 / h**2
        zp = 1.0 + _Z_ASC
        return np.sqrt(Or * zp**4 + Om * zp**3 + 1.0 - Om - Or)
    if bg is None:
        bg = M.background_hs(Om, h, b)
        if bg is None:
            return None
    return bg['H'][::-1]


def chi_grid(Om, h, b, model='hs', bg=None, E=None):
    """int_0^z dz'/E(z') en la grilla (adimensional). Devuelve (E, chi) o (None, None)."""
    E = E_grid(Om, h, b, model, bg) if E is None else E
    if E is None:
        return None, None
    return E, cumulative_trapezoid(1.0 / E, _Z_ASC, initial=0.0)


def D_M(z, Om, h, b, model='hs', bg=None):
    _, chi = chi_grid(Om, h, b, model, bg)
    return None if chi is None else C_KMS / (100.0 * h) * np.interp(z, _Z_ASC, chi)


def all_distances(z, Om, h, b, model='hs', bg=None):
    """Diccionario con H [km/s/Mpc], D_M, D_A, D_L, D_H, D_V [Mpc] en z. None si falla el fondo."""
    E, chi = chi_grid(Om, h, b, model, bg)
    if E is None:
        return None
    z = np.asarray(z, dtype=float)
    H = 100.0 * h * np.interp(z, _Z_ASC, E)
    DM = C_KMS / (100.0 * h) * np.interp(z, _Z_ASC, chi)
    DH = C_KMS / H
    return {'H': H, 'D_M': DM, 'D_A': DM / (1 + z), 'D_L': (1 + z) * DM, 'D_H': DH,
            'D_V': (DM**2 * z * DH)**(1.0 / 3.0)}
