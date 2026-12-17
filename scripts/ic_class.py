#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ic_class.py
===========

Condiciones iniciales (delta_m, d delta_m / da) en a_ini = 0.03 obtenidas con CLASS, para reemplazar a la red neuronal
en MCMC_MG_pedro.initial_conditions. Devuelve exactamente lo mismo que la versión con la red:

  * los mismos 50 modos KH_NN (geomspace(0.01, 0.2, 50) h/Mpc) en el mismo a_ini = 0.03;
  * la misma cola de Eisenstein-Hu para k en (0.2, 5] h/Mpc (forma k^2 T_EH(k), amplitud empalmada con el promedio
    de delta / (k^2 T_EH) en K_MATCH = [0.06, 0.2] h/Mpc).

La única diferencia con la red es de dónde salen los 50 valores en [0.01, 0.2] h/Mpc:

  1. CLASS (Modified_CLASS, >= commit d99fa2c) con 'k_output_values' = los 50 k (en 1/Mpc) y
     'write_delta_prime_file' = 'no' (no se escribe delta_prime_cdm.txt: costo de CLASS sin E/S a disco).
  2. get_perturbations() devuelve, en los pasos aceptados del integrador de CLASS, delta_cdm, delta_b y sus
     derivadas respecto del tiempo conforme (delta_prime_cdm, delta_prime_b; agregadas en Modified_CLASS).
  3. delta_m = (Omega_cdm delta_cdm + Omega_b delta_b) / Omega_m (igual que en la grilla de entrenamiento de la red),
     d/da = (d/dtau) / (a^2 H), con H(z) de CLASS en 1/Mpc.
  4. Interpolación de Hermite cúbica a a_ini = 0.03 entre los dos pasos aceptados que lo rodean (usa delta y
     d delta/da en ambos extremos). Error relativo frente a una integración de CLASS más fina: ~1e-5.

Los parámetros de CLASS son los de main_functions.common_settings (con los que se generó la grilla de entrenamiento de
la red), sin 'compute damping scale' (no cambia las perturbaciones y solo agrega costo). Omega_b es el de CLASS por
defecto (no el omega_b muestreado), igual que en la red, que no tiene Omega_b como input.
"""
import os

import numpy as np

import MCMC_MG_pedro as M

CLASS_FIXED = {'output': 'mPk', 'A_s': 2e-9, 'n_s': 0.965, 'tau_reio': 0.05430842, 'YHe': 0.2454,
               'gauge': 'newtonian', 'write_delta_prime_file': 'no'}
_INST = {}     # una instancia de Class por proceso (los workers de multiprocessing se crean por fork)


def _class():
    pid = os.getpid()
    if pid not in _INST:
        from classy import Class
        _INST[pid] = Class()
    return _INST[pid]


def _hermite(a, y, dy, x):
    """Interpolación cúbica de Hermite de (y, dy/da) en x, con a creciente."""
    i = int(np.searchsorted(a, x, side='right')) - 1
    if i < 0 or i + 1 >= a.size:
        raise ValueError(f'a_ini = {x} fuera del rango de salidas de CLASS [{a[0]}, {a[-1]}]')
    L = a[i + 1] - a[i]
    t = (x - a[i]) / L
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    d00, d10, d01, d11 = (6 * t**2 - 6 * t) / L, 3 * t**2 - 4 * t + 1, (-6 * t**2 + 6 * t) / L, 3 * t**2 - 2 * t
    yv = h00 * y[i] + h10 * L * dy[i] + h01 * y[i + 1] + h11 * L * dy[i + 1]
    dyv = d00 * y[i] + d10 * dy[i] + d01 * y[i + 1] + d11 * dy[i + 1]
    return yv, dyv


def class_ic_nodes(Om, h, kh=None, a_ini=None):
    """delta_m y d delta_m/da de CLASS en a_ini para los k [h/Mpc] pedidos (por defecto KH_NN y A_INI)."""
    kh = M.KH_NN if kh is None else np.atleast_1d(kh)
    a_ini = M.A_INI if a_ini is None else a_ini
    cl = _class()
    cl.empty()
    cl.set(dict(CLASS_FIXED, h=h, Omega_m=Om, k_output_values=','.join(f'{k * h:.10g}' for k in kh)))
    try:
        cl.compute()
        Ob = cl.Omega_b()
        pert = cl.get_perturbations()['scalar']
        if len(pert) != kh.size:
            raise RuntimeError(f'CLASS devolvió {len(pert)} modos y se pidieron {kh.size}: ¿classy sin los límites '
                               'ampliados de Modified_CLASS (128 modos, argumentos de 8192 caracteres)?')
        Oc = Om - Ob
        d, dp = np.empty(kh.size), np.empty(kh.size)
        for j, q in enumerate(pert):
            a = q['a']
            i = int(np.searchsorted(a, a_ini, side='right')) - 1
            sl = slice(max(i, 0), i + 2)                       # los dos pasos que rodean a a_ini
            aa = a[sl]
            H = np.array([cl.Hubble(1.0 / x - 1.0) for x in aa])
            y = (Oc * q['delta_cdm'][sl] + Ob * q['delta_b'][sl]) / Om
            dy = (Oc * q['delta_prime_cdm'][sl] + Ob * q['delta_prime_b'][sl]) / Om / (aa**2 * H)
            d[j], dp[j] = _hermite(aa, y, dy, a_ini)
    finally:
        cl.struct_cleanup()
    return d, dp


def initial_conditions_class(Om, h):
    """Mismo contrato que MCMC_MG_pedro.initial_conditions: delta y delta' en KH_ALL (50 nodos + cola EH)."""
    try:
        d_nn, dp_nn = class_ic_nodes(Om, h)
    except Exception:                                          # CLASS falla -> la teoría devuelve None (log-post -inf)
        n = M.KH_ALL.size
        return np.full(n, np.nan), np.full(n, np.nan)
    S_nn = (M.KH_NN * h)**2 * M.T_EH_nowiggle(M.KH_NN * h, Om, h)
    S_tail = (M.KH_TAIL * h)**2 * M.T_EH_nowiggle(M.KH_TAIL * h, Om, h)
    amp_d = np.mean(d_nn[M._MATCH] / S_nn[M._MATCH])
    amp_dp = np.mean(dp_nn[M._MATCH] / S_nn[M._MATCH])
    return np.concatenate([d_nn, amp_d * S_tail]), np.concatenate([dp_nn, amp_dp * S_tail])
