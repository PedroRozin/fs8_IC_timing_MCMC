# fs8_IC_timing_MCMC

Comparación del costo computacional de un MCMC de $f\sigma_8$ en gravedad modificada (Hu–Sawicki) según de dónde salen
las condiciones iniciales (CI) de las perturbaciones de materia en $a_{\rm ini}=0.02$:

- **red neuronal** entrenada con CLASS (`--ic nn`);
- **CLASS** ([Modified_CLASS](https://github.com/PedroRozin/Modified_CLASS)) en cada evaluación de la likelihood (`--ic class`).

Todo lo demás es idéntico en las dos pipelines: el fondo de Hu–Sawicki, el solver subhorizonte de las perturbaciones,
los 100 modos $k\in[0.01, 1]\,h$/Mpc (todos con CI del método elegido, sin cola de Eisenstein–Hu), las likelihoods ($f\sigma_8$ + CC + Pantheon+ + BAO), los
priors, los walkers iniciales, la semilla y el criterio de convergencia. La configuración es la de la corrida v12 de
`MCMC_full.py` del repositorio del paper, salvo la red (`NN_ic_kdense_ai002_v3`, la del paper, en $a_{\rm ini}=0.02$) y los modos.

## Uso rápido

```bash
pip install -r requirements.txt          # Python 3.10
./install_class.sh                       # compila classy (Modified_CLASS, commit 91ef668) en ese entorno
python tests/smoke_test.py               # ~1 min; tiene que terminar en "TODO OK"
nohup ./run_all.sh > outputs/run_all.log 2>&1 &    # red + CLASS + tabla (horas)
```

Resultados: `outputs/comparison/{nn,class}/vN/` (cadenas, estadísticas, figuras, `timing.json`) y
`outputs/comparison/summary_<vN>_<vM>.md`.

En `CLAUDE.md` están los detalles del método, las condiciones para que la comparación sea válida y cómo retomar
corridas.

## Contenido

| ruta | qué es |
|---|---|
| `scripts/run_comparison.py` | driver: corre la configuración v12 con `--ic nn` o `--ic class` y mide tiempos |
| `scripts/ic_class.py` | CI de CLASS: `k_output_values` + `get_perturbations()` (sin archivo), Hermite a $a=0.02$, en los 100 modos |
| `scripts/summarize_comparison.py` | tabla de tiempos y posteriores, red vs CLASS |
| `scripts/MCMC_full.py`, `MCMC_MG_pedro.py`, `MCMC_SNCC_pedro.py`, `like_*.py`, `distances.py` | código del paper; solo cambian la red, $a_{\rm ini}$ y los modos |
| `source/` | `delta_solver_mg_pedro.py`, `main_functions.py` (del paper) |
| `outputs/neural_networks/NN_ic_kdense_ai002_v3/` | pesos, escaladores y transformaciones de la red |
| `data/` | Pantheon+ (datos, covarianza y caché) y grilla de $r_d$ para BAO |
| `start/v12_bestfit.json` | punto inicial de cada cadena (best fit de la v12) |
| `tests/smoke_test.py`, `tests/reference.json` | verificaciones contra valores de la máquina original |
| `install_class.sh`, `run_all.sh`, `requirements.txt` | instalación y ejecución |
