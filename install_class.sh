#!/usr/bin/env bash
# Compila e instala classy (Modified_CLASS) en el entorno de Python activo.
#   - Modified_CLASS: https://github.com/PedroRozin/Modified_CLASS (público), commit fijo MODIFIED_CLASS_COMMIT.
#     Agrega a CLASS v3.3: delta_prime_cdm/delta_prime_b en get_perturbations(), el parámetro
#     write_delta_prime_file (yes/no) y límites ampliados de k_output_values (128 modos, argumentos de 8192 caracteres).
#   - Requiere numpy, scipy, Cython y setuptools ya instalados en ese entorno (pip install -r requirements.txt).
#   - Uso:  PYTHON=/ruta/a/python ./install_class.sh      (por defecto, el python del PATH)
set -euo pipefail
MODIFIED_CLASS_COMMIT=91ef668
PYTHON=${PYTHON:-python}
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HERE/external/Modified_CLASS"
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/PedroRozin/Modified_CLASS "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$MODIFIED_CLASS_COMMIT"
cd "$DEST/class_public"
rm -rf build
"$PYTHON" -m pip install --no-deps --no-build-isolation --force-reinstall .
cd "$HERE"
"$PYTHON" - <<'PY'
import classy
from classy import Class
c = Class()
c.set({'output': 'mPk', 'k_output_values': ','.join(f'{0.01 * 1.06**i:.8g}' for i in range(50)),
       'write_delta_prime_file': 'no', 'gauge': 'newtonian'})
c.compute()
p = c.get_perturbations()['scalar']
assert len(p) == 50 and 'delta_prime_cdm' in p[0], 'classy no es Modified_CLASS >= 91ef668'
def rss(): return int(open('/proc/self/statm').read().split()[1]) * 4096 / 2**20
c.struct_cleanup()
r0 = rss()
for _ in range(10):
    c.compute(); c.struct_cleanup()
assert rss() - r0 < 30, f'classy pierde memoria ({rss() - r0:.0f} MB en 10 compute): Modified_CLASS < 91ef668'
print('classy OK:', classy.__file__)
PY
