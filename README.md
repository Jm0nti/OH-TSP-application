# Entregable 2 — Optimización Heurística

Solución del **Problema del Agente Viajero (TSP)** mediante dos metaheurísticas:

1. **ABC-M** — *Memetic Artificial Bee Colony* (poblacional, con búsqueda local 2-opt como intensificación).
2. **TS** — *Tabu Search* con vecindario 2-opt completo, atributos tabú basados en aristas removidas, criterio de aspiración y diversificación fuerte por múltiples *double-bridges*.

Instancias evaluadas (TSPLIB, norma `EUC_2D`): `berlin52`, `eil76`, `kroA100`, `eil101` (52 – 101 ciudades). Metodología: 20 corridas independientes por instancia y MH, semillas pareadas, estudio de sensibilidad de parámetros y validación estadística por test de Wilcoxon signed-rank pareado.

---

## Índice

1. [Estructura del repositorio](#1-estructura-del-repositorio)
2. [Requisitos](#2-requisitos)
3. [Ejecución rápida (reproducir todo)](#3-ejecución-rápida-reproducir-todo)
4. [Cómo funciona el código](#4-cómo-funciona-el-código)
5. [Cómo modificar el experimento](#5-cómo-modificar-el-experimento)
6. [Formato de las salidas JSON](#6-formato-de-las-salidas-json)
7. [Regenerar el PDF del informe](#7-regenerar-el-pdf-del-informe)
8. [FAQ y troubleshooting](#8-faq-y-troubleshooting)

---

## 1. Estructura del repositorio

```
Entrega2/
├─ README.md                    ← este archivo
├─ OH - Pautas Entregable 2.pdf ← pautas del profesor (input, no modificar)
│
├─ Pruebas.ipynb                ← Notebook principal: contiene TODAS las MHs y el experimento
├─ tsp_v2.py                    ← Versión .py equivalente al notebook (mismo código,
│                                  se puede ejecutar sin abrir Jupyter)
├─ make_plots.py                ← Genera las figuras del informe a partir de los JSON
│
├─ berlin52.tsp                 ← Instancias TSPLIB (input, no modificar)
├─ eil76.tsp
├─ kroA100.tsp
├─ eil101.tsp
│
├─ results_summary.json         ← OUTPUT: estadísticos + Wilcoxon (multi-instancia)
├─ histories_berlin52.json      ← OUTPUT: trazas de convergencia por semilla
├─ histories_eil76.json
├─ histories_kroA100.json
├─ histories_eil101.json
├─ sensitivity.json             ← OUTPUT: barrido de parámetros
│
├─ convergencia.png             ← OUTPUT: curvas de convergencia (4 subplots)
├─ dispersion.png               ← OUTPUT: boxplot del gap final por instancia
├─ sensibilidad.png             ← OUTPUT: sensibilidad de parámetros
│
├─ IEEE.tex                     ← Informe LaTeX (formato IEEEtran, 3–5 páginas)
└─ Entregable_2__OH.pdf         ← Informe compilado (regenerar con pdflatex tras editar el .tex)
└─Nueva version Informe-TSP.pdf - PDF generado en Overleaf luego de haber ejecutado el archivo .tex de esta version de la implementacion del trabajo
```

**Regla clave:** `Pruebas.ipynb` y `tsp_v2.py` **contienen el mismo código**. Está duplicado por conveniencia:

- **`Pruebas.ipynb`**: es el archivo que se entrega según las pautas ("El código de las diferentes MH debe estar en un solo archivo .ipynb o .py"). Es el que hay que abrir para inspeccionar o modificar interactivamente.
- **`tsp_v2.py`**: útil para lanzar el experimento completo desde terminal en un solo comando (más rápido que ejecutar celda por celda).

Si modifican uno, replicar el cambio en el otro (o borrar `tsp_v2.py` y trabajar solo con el notebook).

---

## 2. Requisitos

- **Python** 3.10 o superior (probado con 3.12.10).
- Librerías:

```
numpy    >= 1.24
scipy    >= 1.10    (para scipy.stats.wilcoxon)
matplotlib >= 3.6   (solo para make_plots.py)
jupyter             (opcional, solo si se quiere abrir el .ipynb)
```

Instalación rápida:

```powershell
pip install numpy scipy matplotlib jupyter
```

No hay dependencias externas del proyecto (no se usa `tsplib95` ni `deap` ni similares — todo es implementación propia).

---

## 3. Ejecución rápida (reproducir todo)

### Opción A — Todo en un solo comando (recomendada)

Desde la carpeta del proyecto:

```powershell
python tsp_v2.py       # ~7 min: corre las 4 instancias × 20 semillas + sensibilidad
python make_plots.py   # ~5 s: genera convergencia.png, dispersion.png, sensibilidad.png
```

Esto sobrescribe todos los archivos `*.json` y `*.png` de resultados.

### Opción B — Desde Jupyter

```powershell
jupyter notebook Pruebas.ipynb
```

Correr celda por celda de arriba a abajo:

1. **Celdas 1–8** (definiciones): rápidas, no producen output.
2. **Celda 15** (corrida principal): ~4 minutos, imprime progreso instancia por instancia.
3. **Celda 17** (sensibilidad): ~3 minutos.

Tras terminar, ejecutar `python make_plots.py` desde terminal para regenerar las figuras.

### Verificar que funcionó

```powershell
python -c "import json; s = json.load(open('results_summary.json')); \
  print({k: v['summary']['ABC']['gap_mean_%'] for k, v in s.items()})"
```

Debe imprimir algo como (números pueden variar ligeramente):

```
{'berlin52': 0.39, 'eil76': 1.38, 'kroA100': 0.39, 'eil101': 0.49}
```

---

## 4. Cómo funciona el código

El código está organizado en **7 bloques lógicos**, cada uno corresponde a una sección del notebook.

### 4.1. Lectura de instancias TSPLIB

- `load_tsplib(path)` — parser robusto que acepta tanto `NAME: xxx` como `NAME : xxx` (los archivos TSPLIB difieren en el espaciado). Devuelve un array NumPy `(n, 2)` con coordenadas.
- `build_distance_matrix(coords)` — matriz euclidiana **redondeada al entero más cercano** (esa es la convención `EUC_2D` de TSPLIB95; el óptimo está calculado con esa métrica).
- `tour_length(tour, dist)` — costo cerrado de un tour, vectorizado.
- `nearest_neighbor_tour(dist, start)` — heurística constructiva NN, usada como solución inicial de TS y como opción de inicialización en ABC-M.

### 4.2. Vecindario 2-opt vectorizado

**Concepto:** un movimiento **2-opt** sobre un tour invierte un segmento `tour[i..j]`. Esto **remueve** dos aristas y **agrega** otras dos:

```
Antes:  ... A → B ... C → D ...        (remueve A→B y C→D)
Después:... A → C ... B → D ...        (agrega  A→C y B→D)
```

- `two_opt_all_deltas(tour, dist)` — para cada par `(i, j)` con `i < j`, calcula el cambio de costo del movimiento 2-opt correspondiente. Devuelve una matriz `(n, n)` en ~1 ms para `n = 100` usando indexación vectorizada de NumPy. Esto es lo que hace viable explorar el vecindario 2-opt COMPLETO en cada iteración de TS y hacer refinamiento memético en ABC-M.
- `two_opt_local_search(tour, dist)` — busca el óptimo local de 2-opt por *best-improvement* (elige el mejor movimiento del vecindario completo, aplica, repite hasta que no haya mejora o se alcancen `2n` movimientos).
- `double_bridge(tour, rng)` — perturbación **4-opt** que corta el tour en 4 segmentos `A|B|C|D` y los recombina como `A|D|C|B`. **No puede deshacerse con movimientos 2-opt**, por lo que es ideal para diversificar cuando el algoritmo queda atrapado en un óptimo local de 2-opt.

### 4.3. ABC memético (ABC-M)

**Idea:** un ABC clásico depende solo de perturbaciones estocásticas y converge lento (~16 % gap en kroA100). La variante **memética** refina cada solución candidata con 2-opt hasta un óptimo local antes de decidir si aceptarla. Resultado: gap medio de **0.39 %** en kroA100.

Función: `abc_memetic_tsp(dist, colony_size, limit, max_iter, ls_max_moves, rng, ...)`.

**Fases del algoritmo (por ciclo):**

| Fase | Qué hace |
|---|---|
| Inicialización | Genera `SN` fuentes (mezcla de tours NN y aleatorios), refina cada una con 2-opt LS. |
| Empleadas | Cada abeja perturba su fuente (`neighbor_move`), refina con 2-opt LS y aplica selección voraz. |
| Observadoras | Selecciona fuentes por ruleta con probabilidad ∝ `1/(1 + coste)`, repite el proceso. |
| Exploradoras | Reemplaza fuentes con `trials > limit` por tours frescos refinados. |

**Parámetros y valores por defecto** (justificados en el estudio de sensibilidad):

| Parámetro | Default | Efecto |
|---|---|---|
| `colony_size` | 15 | Más = mejor pero más lento (retornos decrecientes tras 15–20). |
| `limit` | 20 | Frecuencia de reemplazo scout. Poco crítico en el rango 5–80. |
| `max_iter` | 40 | Número de ciclos. |
| `ls_max_moves` | `2n` | Tope de movimientos 2-opt por refinamiento local. |

### 4.4. Búsqueda Tabú (TS)

Función: `tabu_search_tsp(dist, max_iter, tenure, stall_limit, diversify_after, diversify_strength, rng, ...)`.

**Ciclo principal:**

1. Construir matriz Δ de todos los movimientos 2-opt (vectorizado).
2. Marcar como no admisibles los movimientos tabú, salvo que cumplan el criterio de aspiración (nuevo costo < mejor global).
3. Aplicar el mejor movimiento admisible.
4. Marcar las dos aristas removidas como tabú por `tenure` iteraciones.
5. Si no hay mejora en `diversify_after` iteraciones, reiniciar desde el mejor global perturbado con `diversify_strength` *double-bridges* consecutivos, y limpiar la lista tabú.
6. Terminar tras `stall_limit` iteraciones consecutivas sin mejora.

**Parámetros y valores por defecto** (dependientes del tamaño `n`):

| Parámetro | Default | Efecto |
|---|---|---|
| `tenure` (τ) | `max(7, √n)` ≈ 10 | Duración del tabú. Poco crítico en el rango 5–50. |
| `stall_limit` | `20n` | Criterio de parada. |
| `diversify_after` | `max(50, 1.5n)` | Cuándo diversificar. |
| `diversify_strength` | **5** | **Parámetro crítico**: nº de double-bridges consecutivos por diversificación. Con 1 → gap 2.06 %; con 5 → 0.23 %. |
| `max_iter` | `80n` | Tope duro de iteraciones. |

### 4.5. Corrida principal multi-instancia

Función: `run_instance(instance_path, n_runs, abc_params, ts_params, ...)`.

- Ejecuta las dos MHs `n_runs = 20` veces sobre la instancia dada.
- Usa **semillas pareadas**: la corrida `r` de ABC-M y la de TS enfrentan condiciones estocásticas equivalentes (semillas derivadas de una misma raíz), lo que hace válido el test estadístico pareado.
- Devuelve resultados, historias de convergencia y tiempos de cada corrida.

### 4.6. Test estadístico Wilcoxon

Función: `wilcoxon_paired(a, b)`.

- Wrapper alrededor de `scipy.stats.wilcoxon` con `zero_method="wilcox"` y `alternative="two-sided"`.
- Hipótesis nula: las dos distribuciones de costos son iguales.
- Devuelve `{"statistic", "p_value", "different_at_0.05"}`.

Interpretación: si `p < 0.05` podemos concluir que las dos MHs producen resultados estadísticamente distintos sobre esa instancia; si `p ≥ 0.05` no hay evidencia estadística de diferencia.

### 4.7. Estudio de sensibilidad de parámetros

Función: `parameter_sensitivity(instance_path, algo, param_name, param_values, fixed_params, n_runs)`.

- Fija todos los parámetros a valores dados y barre solo `param_name` sobre `param_values`.
- Ejecuta `n_runs = 5` corridas por valor.
- Devuelve una lista de dicts con `{param, value, mean_cost, std_cost, gap_%, time_total_s}`.

Los 4 barridos que se hacen en la corrida principal:

| Barrido | Rango |
|---|---|
| `abc_colony_size` | [5, 10, 15, 20, 30] |
| `abc_limit` | [5, 10, 20, 40, 80] |
| `ts_tenure` | [5, 10, 15, 20, 30, 50] |
| `ts_diversify_strength` | [1, 2, 3, 5, 8] |

---

## 5. Cómo modificar el experimento

### 5.1. Añadir una instancia TSPLIB

1. Descargar el archivo `.tsp` de [TSPLIB](http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/) o de un mirror (asegurarse de que el `EDGE_WEIGHT_TYPE` sea `EUC_2D`).
2. Guardarlo en la carpeta del proyecto como `mi_instancia.tsp`.
3. Añadir su óptimo conocido al diccionario `KNOWN_OPTIMA` en `tsp_v2.py` (y en la celda 2 del notebook):

   ```python
   KNOWN_OPTIMA = {
       ...
       "mi_instancia": 12345,   # ← óptimo declarado en TSPLIB
   }
   ```

4. Añadirla a la lista `INSTANCES` en la sección `if __name__ == "__main__":`:

   ```python
   INSTANCES = ["berlin52.tsp", ..., "mi_instancia.tsp"]
   ```

5. Re-correr `python tsp_v2.py` y `python make_plots.py`.

### 5.2. Cambiar los parámetros de las MHs

En la función `run_instance`, los dicts `abc_params` y `ts_params` controlan los parámetros de cada MH. Ejemplo:

```python
run_instance("kroA100.tsp", n_runs=20,
              abc_params=dict(colony_size=30, limit=10, max_iter=60),
              ts_params=dict(tenure=15, diversify_strength=3))
```

Cualquier parámetro no especificado usa su default. Los parámetros disponibles están documentados en las firmas de `abc_memetic_tsp` y `tabu_search_tsp`.

### 5.3. Añadir un nuevo barrido de sensibilidad

Agregar una llamada más al bloque de sensibilidad:

```python
sens_out["abc_max_iter"] = parameter_sensitivity(
    "kroA100.tsp", "ABC", "max_iter", [20, 40, 60, 100],
    fixed_params=dict(colony_size=15, limit=20), n_runs=5)
```

`make_plots.py` genera automáticamente un subplot por cada entrada de `sensitivity.json`.

### 5.4. Cambiar el número de corridas

En el `main`, cambiar `N_RUNS`. Recomendaciones:

- **Prototipado / pruebas rápidas**: `N_RUNS = 3` (~1 min total).
- **Reporte final**: `N_RUNS = 20` (~7 min total). Es lo mínimo para que el test Wilcoxon tenga poder estadístico razonable.
- **Corrida definitiva**: `N_RUNS = 30–50` si se quiere más precisión (~10–20 min).

### 5.5. Añadir una tercera metaheurística

1. Escribir la función siguiendo la misma firma:

   ```python
   def mi_mh(dist, ..., rng=None, eval_budget=None, track_history=True):
       ...
       return best_tour, best_cost, history  # history = [(evals, cost), ...]
   ```

2. En `run_instance`, añadir una llamada más y guardar sus resultados con una clave nueva (ej. `"MI_MH"`) en `results`, `histories`, `times`.
3. `make_plots.py` iterará automáticamente sobre las claves de los diccionarios.

---

## 6. Formato de las salidas JSON

### `results_summary.json`

Un dict con una entrada por instancia:

```json
{
  "berlin52": {
    "n": 52,
    "optimal": 7542,
    "summary": {
      "ABC": {"best": 7542, "worst": 7711, "mean": 7571.65, "std": 51.4,
               "mean_time_s": 0.66, "gap_best_%": 0.0, "gap_mean_%": 0.39},
      "TS":  { ... mismos campos ... }
    },
    "wilcoxon": {"statistic": 20.0, "p_value": 0.767,
                  "different_at_0.05": false},
    "raw_results": {"ABC": [7711, 7596, ...], "TS": [...]},
    "times":       {"ABC": [...], "TS": [...]}
  },
  "eil76": { ... },
  ...
}
```

### `histories_<instancia>.json`

Para cada instancia, las trazas completas de convergencia:

```json
{
  "ABC": [
    [[evals_0, cost_0], [evals_1, cost_1], ...],   // corrida 1
    [...],                                          // corrida 2
    ...
  ],
  "TS": [ ... ]
}
```

Cada `[evals, cost]` representa el mejor costo encontrado hasta haber realizado `evals` evaluaciones de la función objetivo. Estos son los datos que `make_plots.py` usa para las curvas de convergencia.

### `sensitivity.json`

Un dict con una entrada por barrido:

```json
{
  "abc_colony_size": [
    {"param": "colony_size", "value": 5,  "mean_cost": 21405.8, "std_cost": 25.6,
      "gap_%": 0.58, "time_total_s": 3.19},
    {"param": "colony_size", "value": 10, ...},
    ...
  ],
  "ts_diversify_strength": [ ... ],
  ...
}
```

---

## 7. Regenerar el PDF del informe

El informe está en `IEEE.tex` (formato IEEEtran, plantilla de conferencia). Para compilarlo se necesita una distribución LaTeX (MikTeX, TeX Live, Overleaf, etc.):

```powershell
pdflatex IEEE.tex
pdflatex IEEE.tex    # segunda pasada para resolver referencias cruzadas
```

O simplemente subir `IEEE.tex` + las 3 figuras PNG a Overleaf.

El PDF resultante se llama `IEEE.pdf`; renombrarlo a `Entregable_2__OH.pdf` para reemplazar el que está en la carpeta.

**Importante:** las 3 figuras (`convergencia.png`, `dispersion.png`, `sensibilidad.png`) tienen que existir en la misma carpeta que el `.tex` al momento de compilar. Si se modifican los experimentos, ejecutar primero `python tsp_v2.py` y `python make_plots.py` antes de recompilar el `.tex`.

---

## 8. FAQ y troubleshooting

**¿Puedo borrar `tsp_v2.py`?**
Sí, es duplicado del contenido del notebook. Sirve solo para lanzar el experimento desde terminal sin abrir Jupyter. Si lo borran, ejecutar el experimento requiere abrir `Pruebas.ipynb` y correr las celdas.

**El experimento tarda mucho.**
El costo dominante es 20 corridas × 4 instancias × 2 MHs. Para pruebas rápidas bajar `N_RUNS` a 3 en el `main`. También se puede correr sobre una sola instancia comentando las demás en `INSTANCES`.

**Los gaps que me da son ligeramente distintos.**
Las semillas están fijadas (`seed_base = 1000`), así que los resultados deberían ser exactamente reproducibles. Si difieren, verificar que la instancia `.tsp` y el óptimo en `KNOWN_OPTIMA` no se hayan modificado, y que la versión de NumPy sea la misma (cambios de versión pueden alterar mínimamente el orden de operaciones en `argsort`, etc.).


**¿Qué diferencia hay entre `ABC` en el JSON y `ABC-M` en el informe?**
Es lo mismo — el código históricamente se llama `abc_memetic_tsp` y la clave en los JSONs quedó como `"ABC"` por concisión. En el informe se usa el nombre completo `ABC-M` (memético) para distinguirlo del ABC canónico. Es solo etiquetado.

**¿Puedo cambiar a otra métrica de distancia (no EUC_2D)?**
Actualmente `build_distance_matrix` asume EUC_2D. Para soportar otras (`ATT`, `GEO`, `CEIL_2D`), habría que extender esa función según la especificación del estándar TSPLIB95.

---

## Créditos

Trabajo desarrollado para el curso **Optimización Heurística** (Prof. Laura Lotero), Facultad de Minas, Universidad Nacional de Colombia, Sede Medellín, semestre 2026-1.

**Autores:** Alejandro Montoya-Vargas, Juan L. Montiel-Villalba, Juliana Ramírez-Tamayo, Juan M. Rodríguez-Sánchez.

**Uso de IA:** Claude (Anthropic) — apoyo para diseño del código, esquema experimental, generación de gráficos y redacción. Ver §VII "Nota sobre el uso de IA" en el informe.
