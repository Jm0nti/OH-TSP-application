"""
================================================================================
 Entregable 2 - Optimizacion Heuristica - Universidad Nacional de Colombia
 Problema: Agente Viajero (TSP)
 Instancias TSPLIB: berlin52, eil76, kroA100, eil101 (52-101 ciudades)
 Metaheuristicas implementadas:
   1) ABC-M - Memetic Artificial Bee Colony (poblacional + 2-opt local search)
   2) TS    - Tabu Search con vecindario 2-opt completo, atributos tabu
              basados en aristas removidas, criterio de aspiracion y
              diversificacion por perturbacion (double-bridge).

 Metodologia:
   - Multiples instancias TSPLIB para evaluar robustez y escalabilidad.
   - Estudio de sensibilidad de parametros (mini grid) para justificar la
     eleccion de los valores usados.
   - Test estadistico de Wilcoxon signed-rank pareado por semilla para
     comparar formalmente ambas metaheuristicas.
   - Curvas de convergencia normalizadas por numero de evaluaciones de la
     funcion objetivo (comparacion justa entre poblacional y trayectoria).

 Apoyo de IA: Claude (Anthropic) - ver nota de uso de IA en el informe.
================================================================================
"""

import math
import random
import time
import json
import os
import numpy as np
from scipy import stats


# ============================================================================
# 1) LECTURA DE INSTANCIAS TSPLIB (EDGE_WEIGHT_TYPE: EUC_2D)
# ============================================================================
KNOWN_OPTIMA = {
    "berlin52": 7542,
    "eil76":    538,
    "kroA100":  21282,
    "eil101":   629,
}


def load_tsplib(path):
    """Parser robusto para archivos TSPLIB EUC_2D (acepta 'NAME:' o 'NAME :').
    Devuelve un ndarray (n, 2) con las coordenadas."""
    coords = []
    reading = False
    with open(path, "r") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("NODE_COORD_SECTION"):
                reading = True
                continue
            if line == "EOF":
                break
            if not line:
                continue
            if reading:
                parts = line.split()
                coords.append((float(parts[1]), float(parts[2])))
    return np.array(coords)


def build_distance_matrix(coords):
    """Matriz euclidiana redondeada al entero mas cercano (norma EUC_2D del
    estandar TSPLIB95). Vectorizada."""
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=2))
    return np.round(d).astype(np.int64)


def tour_length(tour, dist):
    """Longitud de un tour cerrado (vectorizada)."""
    t = np.asarray(tour, dtype=np.int64)
    return int(dist[t, np.roll(t, -1)].sum())


def nearest_neighbor_tour(dist, start=0):
    """Heuristica constructiva Nearest Neighbor."""
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    tour = [start]
    current = start
    for _ in range(n - 1):
        d = dist[current].astype(float).copy()
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        tour.append(nxt)
        visited[nxt] = True
        current = nxt
    return tour


# ============================================================================
# 2) VECINDARIO 2-OPT VECTORIZADO
# ============================================================================
# Para cada par (i, j) con 0 <= i < j <= n-1 (excluyendo el par (0, n-1) que
# corresponde a la identidad ciclica), el movimiento 2-opt invierte el
# segmento tour[i..j]. Esto REMUEVE las aristas (t[i-1], t[i]) y (t[j], t[j+1])
# y AGREGA las aristas (t[i-1], t[j]) y (t[i], t[j+1]).
#
# La funcion two_opt_all_deltas computa la matriz completa de cambios de costo
# en O(n^2) vectorizado con numpy (~1 ms para n=100), lo que permite realizar
# best-improvement 2-opt (tanto en la busqueda local del ABC como en el
# vecindario de la TS) de manera rapida.
# ============================================================================

def two_opt_all_deltas(tour, dist):
    """Matriz (n, n) con delta[i, j] = cambio de costo del 2-opt (i, j) para
    i < j. Entradas con i >= j o (i=0, j=n-1) se ponen a +inf."""
    n = len(tour)
    t = np.asarray(tour, dtype=np.int64)
    t_prev = np.roll(t, 1)   # t_prev[i] = t[i-1] con wrap
    t_next = np.roll(t, -1)  # t_next[j] = t[(j+1) mod n]
    d_rm_i = dist[t_prev, t]  # (n,) dist(t[i-1], t[i])
    d_rm_j = dist[t, t_next]  # (n,) dist(t[j], t[j+1])
    d_ad_ij = dist[t_prev[:, None], t[None, :]]  # (n, n) dist(t[i-1], t[j])
    d_ad_ji = dist[t[:, None], t_next[None, :]]  # (n, n) dist(t[i], t[j+1])
    delta = d_ad_ij + d_ad_ji - d_rm_i[:, None] - d_rm_j[None, :]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    mask[0, n - 1] = False  # excluir identidad ciclica
    return np.where(mask, delta, np.inf)


def two_opt_local_search(tour, dist, max_moves=None):
    """2-opt best-improvement local search hasta optimo local o max_moves.
    Retorna (nuevo_tour, num_movimientos, evaluaciones_aprox)."""
    n = len(tour)
    if max_moves is None:
        max_moves = 4 * n
    tour = list(tour)
    moves = 0
    evals = 0
    while moves < max_moves:
        delta = two_opt_all_deltas(tour, dist)
        idx = np.unravel_index(np.argmin(delta), delta.shape)
        best_delta = float(delta[idx])
        evals += n * (n - 1) // 2  # numero de candidatos evaluados
        if best_delta >= -1e-9:
            break
        i, j = int(idx[0]), int(idx[1])
        tour[i:j + 1] = tour[i:j + 1][::-1]
        moves += 1
    return tour, moves, evals


def double_bridge(tour, rng):
    """Perturbacion 4-opt (double-bridge) que no puede deshacerse con 2-opt;
    ideal para diversificar cuando el algoritmo esta atrapado en un optimo
    local de 2-opt."""
    n = len(tour)
    if n < 8:
        t = tour[:]
        i, j = rng.sample(range(n), 2)
        t[i], t[j] = t[j], t[i]
        return t
    pts = sorted(rng.sample(range(1, n), 3))
    p1, p2, p3 = pts
    A, B, C, D = tour[:p1], tour[p1:p2], tour[p2:p3], tour[p3:]
    return A + D + C + B


# ============================================================================
# 3) MEMETIC ARTIFICIAL BEE COLONY (ABC-M)
# ============================================================================

def abc_memetic_tsp(dist, colony_size=15, limit=20, max_iter=40,
                     ls_max_moves=None, seed=None, rng=None,
                     eval_budget=None, track_history=True):
    """ABC memetico: cada solucion aceptada se refina con 2-opt local search.

    Parametros:
      colony_size    - numero de fuentes (SN); empleadas = observadoras = SN.
      limit          - intentos sin mejora antes de abandonar y hacer scout.
      max_iter       - numero maximo de ciclos.
      ls_max_moves   - tope de movimientos 2-opt por refinamiento (default 2n).
      eval_budget    - detiene la corrida al alcanzar este numero de evals
                       (para comparaciones bajo presupuesto igual con TS).

    Retorna: (best_tour, best_cost, history=[(evals, cost), ...])
    """
    n = dist.shape[0]
    rng = rng or random.Random(seed)
    if ls_max_moves is None:
        ls_max_moves = 2 * n
    evals_counter = [0]

    def refine(tour):
        new_tour, mv, ev = two_opt_local_search(tour, dist,
                                                 max_moves=ls_max_moves)
        evals_counter[0] += ev
        return new_tour, tour_length(new_tour, dist)

    def random_tour():
        # Mezcla NN (calidad) y aleatorio (diversidad)
        if rng.random() < 0.5:
            return nearest_neighbor_tour(dist, start=rng.randrange(n))
        t = list(range(n))
        rng.shuffle(t)
        return t

    def neighbor_move(tour):
        """Perturbacion previa al refinamiento local. 2-opt aleatorio, swap
        o double-bridge — la LS posterior explota lo que la perturbacion
        exploro."""
        new_tour = tour[:]
        p = rng.random()
        if p < 0.55:
            i, j = sorted(rng.sample(range(1, n), 2))
            new_tour[i:j + 1] = new_tour[i:j + 1][::-1]
        elif p < 0.80:
            i, j = rng.sample(range(n), 2)
            new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        else:
            new_tour = double_bridge(new_tour, rng)
        return new_tour

    # Poblacion inicial refinada
    foods, costs, trials = [], [], [0] * colony_size
    for _ in range(colony_size):
        t = random_tour()
        t, c = refine(t)
        foods.append(t)
        costs.append(c)

    best_idx = int(np.argmin(costs))
    best_tour, best_cost = foods[best_idx][:], costs[best_idx]
    history = [(evals_counter[0], best_cost)] if track_history else []

    for it in range(max_iter):
        if eval_budget is not None and evals_counter[0] >= eval_budget:
            break

        # --- Fase de abejas empleadas ---
        for i in range(colony_size):
            cand = neighbor_move(foods[i])
            cand, c_cost = refine(cand)
            if c_cost < costs[i]:
                foods[i], costs[i] = cand, c_cost
                trials[i] = 0
            else:
                trials[i] += 1

        # --- Fase de abejas observadoras (ruleta ~ 1/(1+coste)) ---
        fitness = np.array([1.0 / (1.0 + c) for c in costs])
        probs = fitness / fitness.sum()
        cum = np.cumsum(probs)
        for _ in range(colony_size):
            r = rng.random()
            i = int(np.searchsorted(cum, r))
            i = min(i, colony_size - 1)
            cand = neighbor_move(foods[i])
            cand, c_cost = refine(cand)
            if c_cost < costs[i]:
                foods[i], costs[i] = cand, c_cost
                trials[i] = 0
            else:
                trials[i] += 1

        # --- Fase de abejas exploradoras (scouts) ---
        for i in range(colony_size):
            if trials[i] > limit:
                nt = random_tour()
                foods[i], costs[i] = refine(nt)
                trials[i] = 0

        gen_best = int(np.argmin(costs))
        if costs[gen_best] < best_cost:
            best_cost = costs[gen_best]
            best_tour = foods[gen_best][:]
        if track_history:
            history.append((evals_counter[0], best_cost))

    return best_tour, best_cost, history


# ============================================================================
# 4) TABU SEARCH (TS) - vecindario 2-opt completo con tabu por aristas
# ============================================================================
# - Vecindario: TODOS los movimientos 2-opt (no muestreo aleatorio).
# - Atributos tabu: aristas REMOVIDAS. Un movimiento se prohibe si
#   RESTAURARIA una arista recientemente removida. Concretamente, tras aplicar
#   2-opt sobre (i, j) se remueven (t[i-1], t[i]) y (t[j], t[j+1]), y ambas
#   quedan tabu por 'tenure' iteraciones (no pueden volver a ser removidas —
#   equivalente a no permitir el movimiento inverso).
# - Criterio de aspiracion: se acepta un movimiento tabu si el tour resultante
#   mejora la mejor solucion global encontrada.
# - Diversificacion: tras 'diversify_after' iteraciones sin mejora, la
#   trayectoria se reinicia desde una perturbacion double-bridge del mejor
#   tour global y se limpia la lista tabu.
# ============================================================================

def tabu_search_tsp(dist, max_iter=None, tenure=None,
                     stall_limit=None, diversify_after=None,
                     diversify_strength=5,
                     seed=None, rng=None, eval_budget=None,
                     track_history=True):
    n = dist.shape[0]
    rng = rng or random.Random(seed)

    # Parametros por defecto en funcion de n (calibrados sobre kroA100 en el
    # estudio de sensibilidad; ver Seccion 7).
    if max_iter is None:
        max_iter = 80 * n
    if tenure is None:
        tenure = max(7, int(round(math.sqrt(n))))
    if stall_limit is None:
        stall_limit = 20 * n
    if diversify_after is None:
        diversify_after = max(50, int(1.5 * n))

    evals_counter = [0]

    current = nearest_neighbor_tour(dist, start=rng.randrange(n))
    current_cost = tour_length(current, dist)
    evals_counter[0] += n
    best_tour, best_cost = current[:], current_cost
    tabu = {}  # (u, v) with u<v -> iter en que expira
    history = [(evals_counter[0], best_cost)] if track_history else []
    stall = 0
    stall_since_div = 0

    for it in range(max_iter):
        if stall >= stall_limit:
            break
        if eval_budget is not None and evals_counter[0] >= eval_budget:
            break

        # Matriz de aristas tabu (booleana, simetrica)
        edge_tabu = np.zeros((n, n), dtype=bool)
        expired = []
        for (u, v), exp in tabu.items():
            if exp > it:
                edge_tabu[u, v] = True
                edge_tabu[v, u] = True
            else:
                expired.append((u, v))
        for k in expired:
            del tabu[k]

        # Deltas de todos los movimientos 2-opt (vectorizado)
        delta = two_opt_all_deltas(current, dist)
        evals_counter[0] += n * (n - 1) // 2

        t = np.asarray(current, dtype=np.int64)
        t_prev = np.roll(t, 1)
        t_next = np.roll(t, -1)
        # Es tabu por remocion de (t[i-1], t[i]) o (t[j], t[j+1])?
        tabu_i = edge_tabu[t_prev, t]   # (n,)
        tabu_j = edge_tabu[t, t_next]   # (n,)
        is_tabu = tabu_i[:, None] | tabu_j[None, :]  # (n, n)

        # Aspiracion: nuevo coste < mejor global
        new_cost = current_cost + delta
        aspir = new_cost < best_cost

        # Movimiento admisible = NO tabu, o (tabu y aspiracion)
        admissible = (~is_tabu) | aspir
        delta_masked = np.where(admissible, delta, np.inf)

        idx = np.unravel_index(np.argmin(delta_masked), delta_masked.shape)
        best_delta = float(delta_masked[idx])

        if not np.isfinite(best_delta):
            # Ningun movimiento admisible: reinicio suave
            current = double_bridge(best_tour, rng)
            current_cost = tour_length(current, dist)
            evals_counter[0] += n
            tabu.clear()
            stall_since_div = 0
            if track_history:
                history.append((evals_counter[0], best_cost))
            continue

        i, j = int(idx[0]), int(idx[1])
        a, b = int(t[max(0, i - 1) if i > 0 else -1]), int(t[i])
        # correccion: para i=0, t[i-1] = t[-1] = t[n-1]
        a = int(t[i - 1] if i > 0 else t[n - 1])
        c = int(t[j])
        d = int(t[(j + 1) % n])

        current[i:j + 1] = current[i:j + 1][::-1]
        current_cost = current_cost + best_delta

        # Marcar aristas removidas como tabu
        e1 = (min(a, b), max(a, b))
        e2 = (min(c, d), max(c, d))
        tabu[e1] = it + tenure
        tabu[e2] = it + tenure

        if current_cost < best_cost - 1e-9:
            best_cost = current_cost
            best_tour = current[:]
            stall = 0
            stall_since_div = 0
        else:
            stall += 1
            stall_since_div += 1

        # Diversificacion tras estancamiento (perturbacion fuerte:
        # varios double-bridges consecutivos desde el mejor tour global)
        if stall_since_div >= diversify_after:
            current = best_tour[:]
            for _ in range(diversify_strength):
                current = double_bridge(current, rng)
            current_cost = tour_length(current, dist)
            evals_counter[0] += n
            tabu.clear()
            stall_since_div = 0

        if track_history:
            history.append((evals_counter[0], best_cost))

    return best_tour, best_cost, history


# ============================================================================
# 5) EXPERIMENTOS: multiples instancias, multiples semillas
# ============================================================================

def run_instance(instance_path, n_runs=35, seed_base=1000,
                  abc_params=None, ts_params=None, verbose=True):
    coords = load_tsplib(instance_path)
    dist = build_distance_matrix(coords)
    n = dist.shape[0]

    if abc_params is None:
        abc_params = dict(colony_size=15, limit=20, max_iter=40)
    if ts_params is None:
        ts_params = dict()  # usar defaults dependientes de n

    results = {"ABC": [], "TS": []}
    histories = {"ABC": [], "TS": []}
    times = {"ABC": [], "TS": []}

    for r in range(n_runs):
        rng_abc = random.Random(seed_base + r)
        t0 = time.time()
        _, c_abc, h_abc = abc_memetic_tsp(dist, rng=rng_abc, **abc_params)
        times["ABC"].append(time.time() - t0)
        results["ABC"].append(c_abc)
        histories["ABC"].append(h_abc)

        rng_ts = random.Random(seed_base + 500 + r)
        t0 = time.time()
        _, c_ts, h_ts = tabu_search_tsp(dist, rng=rng_ts, **ts_params)
        times["TS"].append(time.time() - t0)
        results["TS"].append(c_ts)
        histories["TS"].append(h_ts)

        if verbose:
            print(f"[{os.path.basename(instance_path):>12}] "
                  f"run {r + 1:2d}/{n_runs}  "
                  f"ABC={c_abc:>7.0f}  ({times['ABC'][-1]:.2f}s)  "
                  f"TS={c_ts:>7.0f}  ({times['TS'][-1]:.2f}s)")

    return {"n": n, "results": results, "histories": histories, "times": times}


# ============================================================================
# 6) TEST ESTADISTICO WILCOXON (pareado por semilla)
# ============================================================================

def wilcoxon_paired(a, b):
    """Wilcoxon signed-rank test pareado. Retorna dict con estadistico, p-valor
    y decision al nivel alpha=0.05."""
    a = np.asarray(a)
    b = np.asarray(b)
    if np.all(a == b):
        return {"statistic": 0.0, "p_value": 1.0, "different_at_0.05": False}
    stat, p = stats.wilcoxon(a, b, zero_method="wilcox",
                              alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(p),
            "different_at_0.05": bool(p < 0.05)}


# ============================================================================
# 7) ESTUDIO DE SENSIBILIDAD DE PARAMETROS
# ============================================================================

def parameter_sensitivity(instance_path, algo, param_name, param_values,
                           fixed_params, n_runs=5, seed_base=5000):
    coords = load_tsplib(instance_path)
    dist = build_distance_matrix(coords)
    inst = os.path.basename(instance_path).replace(".tsp", "")
    opt = KNOWN_OPTIMA.get(inst, 1.0)

    print(f"\nSensibilidad [{algo}] {param_name} sobre {inst} "
          f"({n_runs} corridas por valor):")
    table = []
    for v in param_values:
        params = dict(fixed_params)
        params[param_name] = v
        costs = []
        t0 = time.time()
        for r in range(n_runs):
            rng = random.Random(seed_base + r)
            if algo == "ABC":
                _, c, _ = abc_memetic_tsp(dist, rng=rng, **params)
            else:
                _, c, _ = tabu_search_tsp(dist, rng=rng, **params)
            costs.append(c)
        elapsed = time.time() - t0
        costs = np.array(costs)
        gap = 100 * (costs.mean() - opt) / opt
        row = {"param": param_name, "value": v,
               "mean_cost": float(costs.mean()),
               "std_cost": float(costs.std()),
               "gap_%": float(gap),
               "time_total_s": elapsed}
        table.append(row)
        print(f"  {param_name}={str(v):>6}  mean={costs.mean():8.1f}  "
              f"std={costs.std():6.1f}  gap={gap:5.2f}%  "
              f"({elapsed:.1f}s total)")
    return table


# ============================================================================
# 8) MAIN
# ============================================================================

if __name__ == "__main__":
    INSTANCES = ["berlin52.tsp", "eil76.tsp", "kroA100.tsp", "eil101.tsp"]
    N_RUNS = 35

    all_results = {}
    for path in INSTANCES:
        inst_name = os.path.basename(path).replace(".tsp", "")
        opt = KNOWN_OPTIMA[inst_name]
        print(f"\n=== {inst_name} (n={None}, opt={opt}) ===")
        out = run_instance(path, n_runs=N_RUNS)

        summary = {}
        for algo in ["ABC", "TS"]:
            arr = np.array(out["results"][algo])
            summary[algo] = {
                "best":          float(arr.min()),
                "worst":         float(arr.max()),
                "mean":          float(arr.mean()),
                "std":           float(arr.std()),
                "mean_time_s":   float(np.mean(out["times"][algo])),
                "gap_best_%":    100 * (arr.min() - opt) / opt,
                "gap_mean_%":    100 * (arr.mean() - opt) / opt,
            }

        wilx = wilcoxon_paired(out["results"]["ABC"], out["results"]["TS"])

        all_results[inst_name] = {
            "n":            out["n"],
            "optimal":      opt,
            "summary":      summary,
            "wilcoxon":     wilx,
            "raw_results":  out["results"],
            "times":        out["times"],
        }

        with open(f"histories_{inst_name}.json", "w") as f:
            json.dump({k: [[list(map(float, pt)) for pt in h] for h in v]
                        for k, v in out["histories"].items()}, f)

    with open("results_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Resumen
    print("\n" + "=" * 78)
    print("RESUMEN GLOBAL")
    print("=" * 78)
    print(f"{'Instancia':<12}{'n':>4}{'opt':>8}  "
          f"{'ABC gap%':>10}{'TS gap%':>10}"
          f"{'ABC time':>10}{'TS time':>10}  {'Wilcoxon p':>12}")
    for inst, R in all_results.items():
        print(f"{inst:<12}{R['n']:>4}{R['optimal']:>8}  "
              f"{R['summary']['ABC']['gap_mean_%']:>9.2f}%"
              f"{R['summary']['TS']['gap_mean_%']:>9.2f}%"
              f"{R['summary']['ABC']['mean_time_s']:>9.2f}s"
              f"{R['summary']['TS']['mean_time_s']:>9.2f}s"
              f"  {R['wilcoxon']['p_value']:>12.4g}")
    print("=" * 78)

    # Sensibilidad (rapida, sobre kroA100)
    print("\n=== SENSIBILIDAD DE PARAMETROS (kroA100, 5 corridas por valor) ===")

    sens_out = {}
    sens_out["abc_colony_size"] = parameter_sensitivity(
        "kroA100.tsp", "ABC", "colony_size", [5, 10, 15, 20, 30],
        fixed_params=dict(limit=20, max_iter=40), n_runs=5)
    sens_out["abc_limit"] = parameter_sensitivity(
        "kroA100.tsp", "ABC", "limit", [5, 10, 20, 40, 80],
        fixed_params=dict(colony_size=15, max_iter=40), n_runs=5)
    sens_out["ts_tenure"] = parameter_sensitivity(
        "kroA100.tsp", "TS", "tenure", [5, 10, 15, 20, 30, 50],
        fixed_params=dict(max_iter=8000, stall_limit=2000,
                          diversify_after=150, diversify_strength=5),
        n_runs=5)


    sens_out["ts_diversify_strength"] = parameter_sensitivity(
        "kroA100.tsp", "TS", "diversify_strength", [1, 2, 3, 5, 8],
        fixed_params=dict(max_iter=8000, stall_limit=2000,
                          diversify_after=150, tenure=10),
        n_runs=5)

    with open("sensitivity.json", "w") as f:
        json.dump(sens_out, f, indent=2)

    print("\nGuardado: results_summary.json, histories_*.json, sensitivity.json")
