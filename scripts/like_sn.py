# -*- coding: utf-8 -*-
"""
like_sn.py
==========

Likelihood de supernovas Ia de Pantheon+ (Scolnic et al. 2022, Brout et al. 2022), SIN SH0ES.
Datos oficiales: https://github.com/PantheonPlusSH0ES/DataRelease/tree/main/Pantheon%2B_Data
(4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat y Pantheon+SH0ES_STAT+SYS.cov), copiados en data/pantheon_plus/.

Selección "Pantheon+ sin SH0ES" (la de Brout et al. 2022 y la likelihood pantheonplus de Cobaya):
  * se usan las curvas de luz con zHD > 0.01 (1590 de 1701); no se usan CEPH_DIST ni IS_CALIBRATOR;
  * covarianza: la STAT+SYS completa recortada a esas filas;
  * M (magnitud absoluta) es un parámetro libre, degenerado con H0 si no hay otro dato que fije la escala.

    mu_obs = m_b_corr - M
    mu_th  = 5 log10[ d_L / Mpc ] + 25,   d_L = (1 + z_HEL) D_M(z_HD)        (Leizerovich et al. 2022, ec. del
    D_M(z) = c int_0^z dz'/H(z')                                              módulo de distancia y d_L)
    chi2   = (mu_obs - mu_th)^T C^-1 (mu_obs - mu_th)

Interfaz igual a like_cc.py: chi2_sn(Om, h, b, M, model, bg) acepta el fondo ya calculado.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distances as D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / 'data' / 'pantheon_plus'
DAT_FILE = DATA_DIR / 'Pantheon+SH0ES.dat'
COV_FILE = DATA_DIR / 'Pantheon+SH0ES_STAT+SYS.cov'
CACHE = DATA_DIR / 'pantheonplus_noSH0ES_zHD0.01.npz'
Z_MIN = 0.01


def _build_cache():
    import pandas as pd
    df = pd.read_csv(DAT_FILE, sep=r'\s+')
    with open(COV_FILE) as fh:
        n = int(fh.readline())
    cov = np.loadtxt(COV_FILE, skiprows=1).reshape(n, n)
    assert n == len(df), 'la covarianza no coincide con el número de supernovas'
    mask = df['zHD'].to_numpy() > Z_MIN
    C = cov[np.ix_(mask, mask)]
    Cinv = np.linalg.inv(C)
    np.savez(CACHE, zhd=df['zHD'].to_numpy()[mask], zhel=df['zHEL'].to_numpy()[mask],
             mb=df['m_b_corr'].to_numpy()[mask], err_diag=np.sqrt(np.diag(C)), Cinv=Cinv,
             cid=df['CID'].to_numpy()[mask].astype(str), n_total=n)


if not CACHE.exists():
    _build_cache()
_d = np.load(CACHE)
Z_HD, Z_HEL, MB = _d['zhd'], _d['zhel'], _d['mb']
ERR_DIAG = _d['err_diag']        # solo para graficar (README de Pantheon+: no ajustar con esto)
CINV = _d['Cinv']
N_SN = len(Z_HD)


def mu_model(z_hd, z_hel, Om, h, b, model='hs', bg=None):
    """Módulo de distancia teórico. Devuelve None si falla el fondo."""
    DM = D.D_M(z_hd, Om, h, b, model, bg)
    if DM is None:
        return None
    return 5.0 * np.log10((1.0 + z_hel) * DM) + 25.0


def chi2_sn(Om, h, b, M, model='hs', bg=None):
    mu = mu_model(Z_HD, Z_HEL, Om, h, b, model, bg)
    if mu is None or not np.all(np.isfinite(mu)):
        return np.inf
    d = MB - M - mu
    return float(d @ CINV @ d)


if __name__ == '__main__':
    print('like_sn.py es un módulo de likelihood (Pantheon+ sin SH0ES); el MCMC se corre con: '
          'python scripts/MCMC_SNCC_pedro.py')
    print(f'{N_SN} supernovas con zHD > {Z_MIN} (de {int(_d["n_total"])}), z en [{Z_HD.min():.4f}, {Z_HD.max():.3f}]')
    for model, b in [('lcdm', 0.0), ('hs', 0.1)]:
        print(f'  {model} b={b}: chi2(Om=0.3, h=0.68, M=-19.40) = {chi2_sn(0.3, 0.68, b, -19.40, model):.2f}')
