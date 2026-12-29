# CLAUDE.md: comparación de tiempos de MCMC, CI de la red vs CI de CLASS

## Objetivo

Medir cuánto tarda un MCMC completo (hasta la convergencia) de Hu–Sawicki con datos reales cuando las condiciones
iniciales (CI) de las perturbaciones de materia, $\delta_m$ y $d\delta_m/da$ en $a_{\rm ini}=0.02$, se obtienen:

- con la **red neuronal** (`--ic nn`), o
- con **CLASS** en cada evaluación de la likelihood (`--ic class`).

El resultado es una tabla de tiempos (pared, CPU, s/paso, tiempo por evaluación) y de posteriores para las 4 cadenas
de cada método. Este repositorio **no** es para cambiar la física, el modelo ni la configuración: es un benchmark. Si
algo no funciona, hay que diagnosticarlo y avisar antes de cambiar código.

## Qué se corre (configuración v12, fija)

`scripts/run_comparison.py --ic {nn,class}` llama a `MCMC_full.main()` con los argumentos de la corrida v12 del paper:

- **Datos:** $f\sigma_8$ (compilación del paper) + cronómetros cósmicos + Pantheon+ (sin SH0ES) + BAO.
- **Cadenas:** 4 por método. ΛCDM, y Hu–Sawicki con $f\sigma_8$ evaluado en $k_*=0.06$, $0.12$ y $0.2\,h$/Mpc (una cadena por $k_*$).
- **Parámetros:** $\Omega_m$, $h$, $\log_{10}b$ (solo HS), $\ln(10^{10}A_s)$, $M$, $\omega_b$.
- **Priors:**
  - $b$ plana en $[10^{-7},1]$, muestreando $\log_{10}b$ con el jacobiano;
  - $\ln(10^{10}A_s)$ con prior gaussiana;
  - $\omega_b$ con prior de BBN.
- **Muestreo:** `emcee`, 40 walkers, semilla 42, como mucho 20000 pasos. Converge cuando $N > 50\,\tau$ y $\tau$ cambia menos de 1%, con chequeo cada 200 pasos.
- **Punto inicial:** el best fit de la v12 (`start/v12_bestfit.json`), igual para los dos métodos. No se corre el Nelder-Mead de `MCMC_full`, que con CLASS tardaría horas en serie. Con la misma semilla, los 40 walkers iniciales son idénticos con la red y con CLASS. El costo del optimizador **no** entra en la comparación.

### Teoría (igual en los dos métodos)

- **Fondo:** Hu–Sawicki (numba) en $z\le20$; para $z>20$, el límite $b\to0$ (H y $r$ de ΛCDM). Para $b\ge10^{-2}$ el fondo HS se integra desde $z=1/a_{\rm ini}-1=49$ (arrancando con valores ΛCDM), para que el transitorio inicial decaiga antes de $z=20$.
- **Perturbaciones:** ecuación subhorizonte con $G_{\rm eff}(k,a)$ de HS desde $a_{\rm ini}=0.02$ (no recién desde $z=20$), integrada para todos los modos a la vez.
- **Modos:** 100 en $[0.01, 1]\,h$/Mpc (`geomspace`). Todos salen del método elegido (red o CLASS) y se integran hasta $k=1\,h$/Mpc. **No** hay cola de Eisenstein–Hu: cortar $\sigma_8$ en $k=1$ en lugar de $5\,h$/Mpc lo baja ~0.1% (0.15% con $\Omega_m=0.45$), igual con los dos métodos.
- **Red:** `NN_ic_kdense_ai002_v3` (la del paper), entrenada con $k\in[5\times10^{-4}, 1.5]\,h$/Mpc y $a\in[0.018, 0.024]$. Error relativo en su control set (15% de las cosmologías, nunca vistas en el entrenamiento; $k_{\rm hor}<k\le1\,h$/Mpc, $0.019\le a<0.023$): media ~$2\times10^{-4}$, p99 ~$1.4\times10^{-3}$, máximo ~$4.2\times10^{-3}$.
- **Observables:** $\sigma_8(z)$ se integra en $\ln k$ sobre los 100 modos, y $f(k_*,z)=a\,\delta'/\delta$.

### Lo único que cambia: `MCMC_MG_pedro.initial_conditions`

- **`--ic nn`:** la red evaluada en $(a=0.02,\ k,\ h,\ \Omega_m)$ para los 100 modos.
- **`--ic class`** (`scripts/ic_class.py`), por cada evaluación de la likelihood:
  1. Corre CLASS con `k_output_values` = los mismos 100 $k$ (en 1/Mpc) y `write_delta_prime_file = 'no'`.
  2. Lee $\delta_{cdm}$, $\delta_b$ y sus derivadas conformes con `get_perturbations()`, en los pasos aceptados del integrador.
  3. Calcula $\delta_m = (\Omega_c\delta_c+\Omega_b\delta_b)/\Omega_m$ y $d/da = (d/d\tau)/(a^2H)$.
  4. Interpola con Hermite cúbico (usa $\delta$ y $\delta'$) a $a=0.02$ exacto, entre los dos pasos que rodean ese valor. El error es ~$10^{-5}$.

## Condiciones para que la comparación sea válida (no negociables)

1. **Mismo hardware y mismas condiciones para los dos métodos.** Las cadenas de la red y las de CLASS tienen que correr en
   la misma máquina, o en nodos del mismo tipo, con el mismo `--ncores` (20 por defecto) y el mismo entorno de Python.
   `summarize_comparison.py` avisa si `hostname` o el modelo de CPU difieren.
2. **Máquina sin otra carga.** Nada más corriendo en el nodo. Nunca correr la red y CLASS a la vez en el mismo nodo. El
   `load average` al empezar cada cadena queda en `timing.json` y en `log.txt`: si es alto, la medición no sirve.
   En un cluster con SLURM, pedir el nodo en modo exclusivo (`--exclusive`) y al menos `--ncores` CPUs.
3. **Un hilo por proceso.** `OMP_NUM_THREADS=1` (y OpenBLAS/MKL). Lo fijan `run_comparison.py` y `run_all.sh`; no
   cambiarlo, porque CLASS usa OpenMP y, si no, compite con los procesos de los walkers.
4. **Núcleos.** Con 40 walkers, `emcee` evalúa 20 a la vez (la mitad del ensamble por movimiento), así que más de 20
   procesos no ayudan. Conviene `--ncores` ≤ núcleos físicos. Con hyperthreading o núcleos de eficiencia, cada
   evaluación se vuelve más lenta en paralelo para los dos métodos por igual. Usar el mismo valor en las dos corridas.
5. **CLASS sin escritura a disco.** `classy` tiene que ser Modified_CLASS ≥ `91ef668` (lo instala `install_class.sh`), con
   `write_delta_prime_file = 'no'`. Ya está fijado en `ic_class.py`; no cambiarlo. Con `'yes'`, ~75% del costo de
   CLASS es escribir `delta_prime_cdm.txt` (un artefacto de depuración), y la comparación sería injusta contra CLASS.
   `smoke_test.py` verifica que el archivo no se cree. Si aparece un `delta_prime_cdm.txt`, algo está mal.
   Además, antes de `91ef668` `struct_cleanup()` no liberaba las perturbaciones (~17 MB perdidos por evaluación con
   100 modos): en horas de cadena eso infla el tiempo de CLASS o termina en falta de memoria. `install_class.sh` y
   `smoke_test.py` lo verifican.
6. **CLASS sin trabajo extra.** Los parámetros de CLASS son los mínimos con los que se generó la grilla de la red, sin
   `compute damping scale` y sin pedir $P(k)$ hasta $k$ altos. No agregar salidas ni precisión.
7. **No tocar la configuración ni el código** entre una corrida y otra: priors, semilla, walkers, punto inicial,
   criterio de convergencia, modos, interpolación de Hermite. Los archivos copiados del paper
   (`MCMC_full.py`, `MCMC_MG_pedro.py`, `MCMC_SNCC_pedro.py`, `like_*.py`, `distances.py`, `source/*`) **no se modifican**.
   Solo difieren del paper en la red, $a_{\rm ini}$ y los modos descritos arriba (red `NN_ic_kdense_ai002_v3` en $a_{\rm ini}=0.02$, 100 modos hasta $k=1\,h$/Mpc, sin cola EH).
   `timing.json` registra el commit del repo y si había cambios sin commitear (`repo_dirty`).
8. **Retomar está permitido** (`--resume vN`), siempre en el mismo hardware. Las cadenas ya convergidas se saltean y
   cada tramo nuevo se agrega a `timing.json`. `summarize_comparison.py` suma los tramos.

## Pasos

```bash
# 1. entorno (Python 3.10). Sin GPU, conviene torch de CPU:
#    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# 2. CLASS (clona Modified_CLASS en external/ y compila classy en el python indicado)
PYTHON=$(which python) ./install_class.sh
# 3. verificación (~1 min): tiene que terminar en "TODO OK"
python tests/smoke_test.py
# 4. prueba de punta a punta (~1 min con la red, ~7 min con CLASS); salidas en outputs/comparison/<ic>/quick_test
python scripts/run_comparison.py --ic nn --quick
python scripts/run_comparison.py --ic class --quick
# 5. comparación completa (red, CLASS y tabla), en segundo plano
NCORES=20 nohup ./run_all.sh > outputs/run_all.log 2>&1 &
# si se corta (p. ej. por el límite de tiempo de un job), retomar cada método por separado:
python scripts/run_comparison.py --ic class --resume v1 --ncores 20
python scripts/summarize_comparison.py --nn v1 --class v1
```

El smoke test compara contra `tests/reference.json` (calculado en la máquina original):

- las CI de CLASS (diferencia < $10^{-6}$);
- la red contra CLASS para $0.01\le k\le1\,h$/Mpc (< $5\times10^{-3}$);
- el log-posterior en el punto inicial de cada cadena, con la red y con CLASS (diferencia < $10^{-6}$).

Si alguno falla, **no lanzar la comparación**: indica otra versión de CLASS, de los datos o de las librerías.

## Tiempos de referencia (máquina original)

Intel Core Ultra 9 185H, 22 hilos, WSL2.

Con la configuración actual (red `NN_ic_kdense_ai002_v3` en $a_{\rm ini}=0.02$, 100 modos hasta $k=1\,h$/Mpc, sin cola EH):

- **Una evaluación del log-posterior, 1 proceso:**
  - red: ~3 ms para ΛCDM o $b$ grande; 25–50 ms para $b\sim10^{-5}$–$10^{-3}$, donde domina el fondo HS rígido;
  - CLASS: 450–530 ms, casi independiente de $b$ (con $a_{\rm ini}=0.03$ eran 700–900 ms: CLASS integra hasta un $a$ menor).
- **Prueba `--quick`** (16 walkers, 16 procesos):
  - red: 0.025–0.10 s/paso;
  - CLASS: 1.9–2.1 s/paso.
- **Estimación con CLASS:** ~2 s/paso con 40 walkers y 20 procesos. Para ~27000 pasos en total son **~15 h**. El número de pasos hasta converger no tiene por qué coincidir con la v12.

Con la configuración anterior (50 modos de la red hasta $0.2\,h$/Mpc y cola EH hasta 5), la v12 con la red y 20 procesos
dio 7400, 7200, 4400 y 8000 pasos (ΛCDM, $k_*=0.06, 0.12, 0.2$), con 3.9, 26.4, 13.9 y 21.4 min de muestreo (~1.1 h).

La relación CLASS/red **no es un número fijo**. Depende de la región de $b$ que exploran las cadenas: con la red, el costo
lo domina el fondo HS cuando $b$ es chico; con CLASS, lo domina CLASS. En la prueba corta dio ~78× para ΛCDM y ~20× para HS.

## Salidas

`outputs/comparison/{nn,class}/vN/`:

- de `MCMC_full`: `config.json`, `status.json`, `log.txt`, `chains/*.h5`, `samples/`, `stats/`, `tables/`, `figures/`;
- `timing.json`: por cadena y por tramo, con pasos, tiempo de pared, CPU del proceso principal y de los workers, número de evaluaciones, s/paso, tiempo de una evaluación en un proceso (mediana y 16–84%), núcleos y datos de la máquina (hostname, CPU, load average, `classy` usado, commit del repo); además, el tiempo del post-procesado;
- `summary_<vN>_<vM>.md/.json`: la tabla final, en `outputs/comparison/`.

Para devolver los resultados alcanza con `summary_*.md/.json`, más `timing.json`, `status.json`, `log.txt` y
`stats/summary.json` de cada `vN`. Las cadenas (`chains/*.h5`) solo si se piden.

## Cosas conocidas (no son errores)

- **Red vs CLASS:** las CI difieren en ≲ $10^{-3}$ (hasta $4.2\times10^{-3}$ en el peor caso del control set de la red).
  Las posteriores de red y CLASS deberían coincidir dentro de la dispersión de las cadenas.
- **Cadenas distintas:** como los log-posteriores de los dos métodos difieren en ~$10^{-3}$, las cadenas se separan
  después de los primeros pasos aunque arranquen de los mismos walkers. Es esperable.
- **Mensaje de Nelder-Mead:** `log.txt` muestra "Punto inicial (Nelder-Mead)" con un tiempo ~0. Es el punto fijo de la
  v12, no una optimización (lo aclara la línea anterior).
- **$\Omega_b$ de CLASS:** las CI de CLASS usan el $\Omega_b$ por defecto de CLASS, igual que la grilla de entrenamiento de
  la red. El $\omega_b$ muestreado entra solo en el fondo y en BAO.
