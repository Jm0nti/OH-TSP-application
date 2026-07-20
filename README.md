# Entregable 2 — Optimización Heurística

**Curso:** Optimización Heurística (Prof. Laura Lotero) · Facultad de Minas · Universidad Nacional de Colombia · 2026-1

**Autores:** Alejandro Montoya-Vargas · Juan L. Montiel-Villalba · Juliana Ramírez-Tamayo · Juan M. Rodríguez-Sánchez

**Problema:** Agente Viajero (TSP) — NP-Completo.

**Metaheurísticas implementadas** (ambas distintas de las del Entregable 1):

1. **ABC-M** — *Memetic Artificial Bee Colony* (poblacional + búsqueda local 2-opt como intensificación).
2. **TS** — *Tabu Search* con vecindario 2-opt completo, atributos tabú por aristas removidas, criterio de aspiración y diversificación fuerte por múltiples *double-bridges*.

Se evalúan sobre 4 instancias TSPLIB (`berlin52`, `eil76`, `kroA100`, `eil101`) con 35 corridas independientes por instancia y MH, estudio de sensibilidad de parámetros y validación estadística por test de Wilcoxon signed-rank pareado.

---

## Contenido de la carpeta

| Archivo | Qué es |
|---|---|
| `tsp_v2.py` | **Código fuente único.** Implementa las dos metaheurísticas y ejecuta el experimento completo. |
| `make_plots.py` | Genera las figuras del informe (convergencia, dispersión, sensibilidad) a partir de los JSON. |
| `berlin52.tsp`, `eil76.tsp`, `kroA100.tsp`, `eil101.tsp` | Instancias TSPLIB (formato `EUC_2D`). |
| `results_summary.json` | Estadísticos por instancia (mejor/peor/media/desv./gap/tiempo) + p-valor de Wilcoxon. |
| `histories_<instancia>.json` | Trazas de convergencia (evaluaciones, costo) de las 35 corridas. |
| `sensitivity.json` | Barrido de parámetros: `colony_size`, `limit`, `tenure`, `diversify_strength`. |

Los archivos `.json` **ya están pre-computados** — se pueden inspeccionar sin volver a correr nada.

---

## Requisitos

- Python 3.10 o superior.
- Librerías: `numpy`, `scipy`, `matplotlib`.

```powershell
pip install numpy scipy matplotlib
```

---

## Ejecutar el experimento (opcional, ~7 minutos)

Desde esta carpeta:

```powershell
python tsp_v2.py         # sobrescribe results_summary.json, histories_*.json, sensitivity.json
python make_plots.py     # genera convergencia.png, dispersion.png, sensibilidad.png
```

Los resultados están fijados con semilla, por lo que las corridas son **reproducibles**: los números que se generen deben coincidir exactamente con los reportados en el informe.

Para inspeccionar sin ejecutar, basta con abrir cualquier `.json` en un editor de texto.

---

## Estructura del código (`tsp_v2.py`)

El archivo está organizado en 7 bloques comentados:

1. **Lectura de instancias TSPLIB** — parser + matriz de distancias euclidiana redondeada.
2. **Vecindario 2-opt vectorizado** — matriz Δ completa en NumPy (~1 ms para n=100).
3. **Memetic ABC (ABC-M)** — poblacional con refinamiento 2-opt por individuo.
4. **Tabu Search** — vecindario 2-opt completo, tabú por aristas, aspiración y diversificación.
5. **Corrida multi-instancia** — `run_instance()` con semillas pareadas.
6. **Test estadístico Wilcoxon** — comparación pareada ABC-M vs. TS.
7. **Estudio de sensibilidad** — barrido de parámetros con `parameter_sensitivity()`.

El bloque `if __name__ == "__main__":` al final ejecuta todo el experimento y guarda los resúmenes.

---

## Nota sobre uso de IA

Se utilizó **Claude (Anthropic)** como apoyo para: estructurar y redactar el código de las metaheurísticas, diseñar el esquema experimental (semillas pareadas, sensibilidad, Wilcoxon), y generar gráficos. Todo el código y resultados fueron ejecutados y verificados por los autores. Detalle completo en la §VII del informe.
