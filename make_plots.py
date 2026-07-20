"""
================================================================================
 make_plots.py - Generacion de graficos para el informe del Entregable 2
================================================================================
Lee los archivos JSON producidos por tsp_v2.py:
  - results_summary.json      (metricas por instancia + Wilcoxon)
  - histories_<instancia>.json (curvas de convergencia por semilla)
  - sensitivity.json          (barrido de parametros)

Y produce:
  - convergencia.png    : curvas de convergencia promedio por instancia,
                          eje X = numero de evaluaciones (comparacion justa
                          entre poblacional y trayectoria).
  - dispersion.png      : boxplots comparativos de gap final por instancia.
  - sensibilidad.png    : evolucion del gap frente a cada parametro barrido.

Apoyo de IA: Claude (Anthropic) - ver nota de uso de IA en el informe.
================================================================================
"""

import json
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLOR_ABC = "#1f77b4"
COLOR_TS  = "#d62728"
COLOR_OPT = "#555555"


def load_summary(path="results_summary.json"):
    with open(path) as f:
        return json.load(f)


def load_histories(instance):
    """Retorna dict {'ABC': [[(evals, cost), ...], ...], 'TS': [...]}."""
    with open(f"histories_{instance}.json") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Figura 1: convergencia promedio por instancia (eje X = evaluaciones)
# ----------------------------------------------------------------------------
def plot_convergence(summary):
    instances = list(summary.keys())
    n_inst = len(instances)
    ncols = 2
    nrows = int(np.ceil(n_inst / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.6 * nrows),
                              squeeze=False)

    for k, inst in enumerate(instances):
        ax = axes[k // ncols, k % ncols]
        H = load_histories(inst)
        opt = summary[inst]["optimal"]

        for algo, color in [("ABC", COLOR_ABC), ("TS", COLOR_TS)]:
            # Cada historia es una lista de [evals, cost]
            all_hists = H[algo]
            # Unificar el eje X: interpolar sobre una grilla comun de evals
            max_ev = max(h[-1][0] for h in all_hists)
            grid = np.linspace(0, max_ev, 400)
            curves = []
            for h in all_hists:
                ev = np.array([p[0] for p in h])
                co = np.array([p[1] for p in h])
                # Convergencia es no-creciente; interpolamos por escalera
                idx = np.searchsorted(ev, grid, side="right") - 1
                idx = np.clip(idx, 0, len(co) - 1)
                curves.append(co[idx])
            curves = np.array(curves)
            mean_c = curves.mean(axis=0)
            std_c = curves.std(axis=0)
            gap_mean = 100 * (mean_c - opt) / opt
            gap_lo = 100 * (mean_c - std_c - opt) / opt
            gap_hi = 100 * (mean_c + std_c - opt) / opt

            ax.plot(grid, gap_mean, label=algo, color=color, linewidth=1.6)
            ax.fill_between(grid, gap_lo, gap_hi, color=color, alpha=0.15)

        ax.axhline(0, color=COLOR_OPT, linestyle="--", linewidth=0.8,
                    label="Optimo")
        ax.set_xlabel("Evaluaciones de la funcion objetivo")
        ax.set_ylabel("Gap sobre el optimo (%)")
        ax.set_title(f"{inst} (n={summary[inst]['n']}, opt={opt})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=-0.5)

    # Ocultar ejes sobrantes
    for k in range(n_inst, nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")

    fig.suptitle("Convergencia promedio - ABC-M vs. Busqueda Tabu",
                  fontsize=12, y=1.00)
    fig.tight_layout()
    fig.savefig("convergencia.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  convergencia.png")


# ----------------------------------------------------------------------------
# Figura 2: boxplots de dispersion final por instancia
# ----------------------------------------------------------------------------
def plot_dispersion(summary):
    instances = list(summary.keys())
    n_inst = len(instances)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    positions = []
    data = []
    colors = []
    labels_at = []
    label_txt = []

    step = 3
    for k, inst in enumerate(instances):
        opt = summary[inst]["optimal"]
        abc_gap = [100 * (c - opt) / opt for c in summary[inst]["raw_results"]["ABC"]]
        ts_gap  = [100 * (c - opt) / opt for c in summary[inst]["raw_results"]["TS"]]
        data.append(abc_gap);  positions.append(step * k + 1); colors.append(COLOR_ABC)
        data.append(ts_gap);   positions.append(step * k + 2); colors.append(COLOR_TS)
        labels_at.append(step * k + 1.5); label_txt.append(f"{inst}\n(n={summary[inst]['n']})")

    bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
    for element in ["whiskers", "caps"]:
        for line, c in zip(bp[element], np.repeat(colors, 2)):
            line.set_color(c)
    for median in bp["medians"]:
        median.set_color("black")

    ax.axhline(0, color=COLOR_OPT, linestyle="--", linewidth=0.8)
    ax.set_xticks(labels_at)
    ax.set_xticklabels(label_txt)
    ax.set_ylabel("Gap sobre el optimo (%)")
    ax.set_title("Dispersion del gap final (35 corridas independientes)")
    ax.grid(alpha=0.3, axis="y")

    # Leyenda manual
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COLOR_ABC, alpha=0.55, label="ABC-M"),
                        Patch(facecolor=COLOR_TS,  alpha=0.55, label="TS")],
                loc="upper left")

    fig.tight_layout()
    fig.savefig("dispersion.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  dispersion.png")


# ----------------------------------------------------------------------------
# Figura 3: sensibilidad de parametros
# ----------------------------------------------------------------------------
def plot_sensitivity(path="sensitivity.json"):
    if not os.path.exists(path):
        print(f"  (skip) {path} no existe")
        return
    with open(path) as f:
        sens = json.load(f)

    n_params = len(sens)
    ncols = min(3, n_params)
    nrows = int(np.ceil(n_params / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows),
                              squeeze=False)

    for k, (key, rows) in enumerate(sens.items()):
        ax = axes[k // ncols, k % ncols]
        xs = [r["value"] for r in rows]
        gaps = [r["gap_%"] for r in rows]
        stds = [100 * r["std_cost"] / r["mean_cost"] for r in rows]
        # etiqueta legible
        algo, pname = key.split("_", 1)
        algo = algo.upper()
        color = COLOR_ABC if algo == "ABC" else COLOR_TS
        ax.errorbar(range(len(xs)), gaps, yerr=stds, fmt="o-",
                     color=color, capsize=3, linewidth=1.5)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_xlabel(pname)
        ax.set_ylabel("Gap medio (%)")
        ax.set_title(f"{algo}: sensibilidad a {pname}")
        ax.grid(alpha=0.3)

    for k in range(n_params, nrows * ncols):
        axes[k // ncols, k % ncols].axis("off")

    fig.tight_layout()
    fig.savefig("sensibilidad.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  sensibilidad.png")


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    summary = load_summary()
    print("Generando graficos:")
    plot_convergence(summary)
    plot_dispersion(summary)
    plot_sensitivity()
    print("Listo.")
