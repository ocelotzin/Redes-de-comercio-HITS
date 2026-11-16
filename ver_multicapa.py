#!/usr/bin/env python3
"""
ver_red_multicapa.py - Dibuja la red de comercio MULTICAPA de UN anio (capas = sectores HS).

Estilos:
  apilada  (default) cada sector es un plano en perspectiva, apilados; cada pais ocupa la misma
           posicion en todos los planos y una linea punteada une sus copias entre sectores
  paneles  un panel por sector con la misma disposicion de paises (mas facil de leer)
  py3plex  vista 'diagonal' de py3plex (esquematica, sin etiquetas)

Tamano del nodo = PageRank multicapa del pais EN ESE SECTOR (supra-red de py3plex, calculado con
todos los sectores) o su comercio en ese sector. Color = pais (mismo color en todas las capas).

Ejemplos:
  python ver_red_multicapa.py --anios 2024 --carpeta datos
  python ver_red_multicapa.py --anios 2024 --carpeta datos --capas maquinaria minerales transporte quimicos
  python ver_red_multicapa.py --baci BACI_HS92_Y2024_V202601.csv --estilo paneles --top-paises 25
  python ver_red_multicapa.py --anios 2024 --carpeta datos --por capitulo --capas HS27 HS84 HS85 HS87
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import cm
from matplotlib.patches import FancyArrowPatch, Polygon

import baci_py3plex as bp
from baci_comun import args_datos, cargar_comercio, cargar_paises, localizar_archivos, parametros

COLOR_CAPA = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]


# --------------------------------------------------------------------------- #
# Datos para el dibujo
# --------------------------------------------------------------------------- #
def preparar(red, capas, top_paises, top_aristas, tam_por, alpha, semilla):
    p = red.pares[red.pares["capa"].isin(capas)]
    comercio = (p.groupby("iso_i")["v"].sum().add(p.groupby("iso_j")["v"].sum(), fill_value=0))
    paises = list(comercio.nlargest(top_paises).index)
    p = p[p["iso_i"].isin(paises) & p["iso_j"].isin(paises)]

    aristas = {c: g.nlargest(top_aristas, "v")[["iso_i", "iso_j", "v"]].itertuples(index=False, name=None)
               for c, g in p.groupby("capa")}
    aristas = {c: list(aristas.get(c, [])) for c in capas}

    # Disposicion comun: spring sobre la red agregada de los sectores elegidos (pesos en log)
    agg = p.groupby(["iso_i", "iso_j"])["v"].sum()
    G = nx.Graph()
    G.add_nodes_from(paises)
    for (u, v), w in agg.items():
        peso = np.log10(w + 1) + G.get_edge_data(u, v, {"weight": 0})["weight"]
        G.add_edge(u, v, weight=peso)
    pos = nx.spring_layout(G, weight="weight", k=2.2 / np.sqrt(max(len(G), 1)), iterations=300, seed=semilla)
    xy = np.array(list(pos.values()))
    xy = (xy - xy.mean(0)) / (np.abs(xy - xy.mean(0)).max(0) + 1e-9)    # a [-1, 1]
    pos = dict(zip(pos.keys(), xy))

    if tam_por == "pagerank":
        _, por_capa = bp.pagerank_supra(red, alpha)
        tam = por_capa.reindex(index=paises, columns=capas).fillna(0)
    else:
        tam = (p.groupby(["iso_i", "capa"])["v"].sum().unstack().reindex(index=paises, columns=capas).fillna(0)
               .add(p.groupby(["iso_j", "capa"])["v"].sum().unstack().reindex(index=paises, columns=capas)
                    .fillna(0)))
    presentes = {c: set(p.loc[p["capa"] == c, "iso_i"]) | set(p.loc[p["capa"] == c, "iso_j"]) for c in capas}
    valor_capa = red.pares.groupby("capa")["v"].sum()
    return paises, pos, aristas, tam, presentes, valor_capa


def _valor(kusd):
    """Miles de USD -> texto legible."""
    mm = kusd / 1e6                                  # miles de millones de USD
    return f"{mm:,.0f} mil M USD" if mm >= 10 else f"{mm:,.2f} mil M USD" if mm >= 0.01 else f"{kusd / 1e3:,.1f} M USD"


def _escala_tam(v, vmax):
    return 30 + 900 * np.sqrt(v / vmax) if vmax > 0 else np.full_like(v, 80.0)


def _anchos(aristas_todas):
    w = np.log10(np.array([a[2] for a in aristas_todas]) + 1)
    if len(w) == 0:
        return lambda x: 1.0
    lo, hi = w.min(), w.max()
    return lambda x: 0.4 + 3.2 * (np.log10(x + 1) - lo) / (hi - lo + 1e-9)


# --------------------------------------------------------------------------- #
# Estilo 'apilada'
# --------------------------------------------------------------------------- #
def dibujar_apilada(datos, capas, titulo, params, salida, mostrar):
    paises, pos, aristas, tam, presentes, valor_capa = datos
    L = len(capas)
    sep = 1.55                                     # distancia vertical entre planos

    def proy(xy, k):                               # perspectiva oblicua: plano inclinado
        x, y = xy
        return np.array([x * 1.25 + y * 0.55, y * 0.42 + k * sep])

    fig, ax = plt.subplots(figsize=(15, 3.2 + 2.7 * L))
    color_pais = {c: cm.tab20(i % 20) for i, c in enumerate(paises)}
    ancho = _anchos([a for c in capas for a in aristas[c]])
    vmax = tam.to_numpy().max()

    for k, capa in enumerate(capas):
        col = COLOR_CAPA[k % len(COLOR_CAPA)]
        esq = [proy(p, k) for p in [(-1.15, -1.15), (1.15, -1.15), (1.15, 1.15), (-1.15, 1.15)]]
        ax.add_patch(Polygon(esq, closed=True, fc=col, ec=col, alpha=0.10, lw=1.5, zorder=k * 10))
        ax.add_patch(Polygon(esq, closed=True, fill=False, ec=col, alpha=0.6, lw=1.2, zorder=k * 10))
        ax.text(esq[0][0] - 0.12, esq[0][1] + 0.1,
                f"{capa}\n{_valor(valor_capa.get(capa, 0))}",
                ha="right", va="bottom", fontsize=10, fontweight="bold", color=col)

        for u, v, w in aristas[capa]:
            a, b = proy(pos[u], k), proy(pos[v], k)
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=ancho(w),
                                         color=col, alpha=0.55, connectionstyle="arc3,rad=0.15",
                                         shrinkA=5, shrinkB=6, zorder=k * 10 + 1))
        nodos = [n for n in paises if n in presentes[capa]]
        xy = np.array([proy(pos[n], k) for n in nodos]) if nodos else np.zeros((0, 2))
        if len(nodos):
            ax.scatter(xy[:, 0], xy[:, 1], s=_escala_tam(tam.loc[nodos, capa].to_numpy(), vmax),
                       c=[color_pais[n] for n in nodos], edgecolors="black", linewidths=0.6, zorder=k * 10 + 2)
            for n, (x, y) in zip(nodos, xy):
                ax.text(x, y, n, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=k * 10 + 3)

    # Aristas entre capas: mismo pais en planos consecutivos donde aparece
    for n in paises:
        ks = [k for k, c in enumerate(capas) if n in presentes[c]]
        for k1, k2 in zip(ks[:-1], ks[1:]):
            a, b = proy(pos[n], k1), proy(pos[n], k2)
            ax.plot([a[0], b[0]], [a[1], b[1]], ls=":", lw=0.7, color="#555555", alpha=0.45, zorder=k1 * 10 + 5)

    ax.set_xlim(-2.4, 2.1)
    ax.set_ylim(-0.75, (L - 1) * sep + 0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{titulo}\n{params}\n"
                 "flechas: exportador → importador (grosor = valor) · punteado: mismo país en otro sector",
                 fontsize=10)
    _guardar(fig, salida, mostrar)


# --------------------------------------------------------------------------- #
# Estilo 'paneles'
# --------------------------------------------------------------------------- #
def dibujar_paneles(datos, capas, titulo, params, salida, mostrar):
    paises, pos, aristas, tam, presentes, valor_capa = datos
    L = len(capas)
    cols = 2 if L in (2, 4) else min(L, 3)
    filas = int(np.ceil(L / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(6.2 * cols, 5.6 * filas + 1.2), squeeze=False)
    color_pais = {c: cm.tab20(i % 20) for i, c in enumerate(paises)}
    ancho = _anchos([a for c in capas for a in aristas[c]])
    vmax = tam.to_numpy().max()

    for ax, (k, capa) in zip(axs.flat, enumerate(capas)):
        col = COLOR_CAPA[k % len(COLOR_CAPA)]
        H = nx.DiGraph()
        H.add_weighted_edges_from(aristas[capa])
        nodos = [n for n in paises if n in presentes[capa]]
        H.add_nodes_from(nodos)
        tams = _escala_tam(tam.loc[nodos, capa].to_numpy(), vmax)
        for (u, v, w) in aristas[capa]:
            nx.draw_networkx_edges(H, pos, edgelist=[(u, v)], width=ancho(w), edge_color=col, alpha=0.55,
                                   arrows=True, arrowstyle="-|>", arrowsize=9, connectionstyle="arc3,rad=0.15",
                                   node_size=tams[nodos.index(v)] if v in nodos else 100, ax=ax)
        nx.draw_networkx_nodes(H, pos, nodelist=nodos, node_size=tams, node_color=[color_pais[n] for n in nodos],
                               edgecolors="black", linewidths=0.6, ax=ax)
        nx.draw_networkx_labels(H, pos, {n: n for n in nodos}, font_size=7, font_weight="bold", ax=ax)
        ax.set_title(f"{capa} · {_valor(valor_capa.get(capa, 0))}", fontsize=11, color=col,
                     fontweight="bold")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        for s in ax.spines.values():
            s.set_edgecolor(col)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axs.flat[L:]:
        ax.axis("off")
    fig.suptitle(f"{titulo}\n{params}\nflechas: exportador → importador (grosor = valor)", fontsize=10)
    _guardar(fig, salida, mostrar)


def _guardar(fig, salida, mostrar):
    fig.tight_layout()
    if salida:
        fig.savefig(salida, dpi=160, bbox_inches="tight")
        print(f"Imagen guardada en: {salida}")
    if mostrar:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args_datos(p)
    m = p.add_argument_group("red multicapa")
    m.add_argument("--por", choices=["sector", "capitulo"], default="sector")
    m.add_argument("--capas", nargs="+", metavar="CAPA", help="Capas a dibujar (default: las 4 de mayor valor)")
    m.add_argument("--omega", type=float, default=0.1, help="Acoplamiento entre capas (default 0.1)")
    m.add_argument("--min-flujo", type=float, default=0, help="Descarta flujos menores (kUSD) antes de calcular")
    m.add_argument("--alpha", type=float, default=0.85, help="Amortiguamiento de PageRank (default 0.85)")
    d = p.add_argument_group("dibujo")
    d.add_argument("--estilo", choices=["apilada", "paneles", "py3plex"], default="apilada")
    d.add_argument("--top-paises", type=int, default=20, help="Paises a mostrar, por comercio en esas capas (20)")
    d.add_argument("--top-aristas", type=int, default=25, help="Flujos mayores a dibujar por capa (25)")
    d.add_argument("--tam-por", choices=["pagerank", "comercio"], default="pagerank",
                   help="Tamano del nodo: PageRank multicapa en ese sector o comercio en ese sector")
    d.add_argument("--semilla", type=int, default=42)
    p.add_argument("--salida", default="red_multicapa.png")
    p.add_argument("--no-mostrar", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    if not Path(a.paises).exists():
        sys.exit(f"No encuentro el archivo: {a.paises} (usa --paises)")
    archivos = localizar_archivos(a)
    if len(archivos) > 1:
        sys.exit("ver_red_multicapa.py usa un solo anio (p.ej. --anios 2024).")
    anio, ruta = next(iter(archivos.items()))
    print(f"Cargando BACI {anio or ''}...")
    red = bp.construir_multicapa(cargar_comercio(ruta), cargar_paises(a.paises), por=a.por,
                                 min_flujo=a.min_flujo, omega=a.omega)
    print("   " + red.resumen())

    capas = a.capas or list(red.pares.groupby("capa")["v"].sum().nlargest(4).index)
    faltan = [c for c in capas if c not in red.capas]
    if faltan:
        sys.exit(f"Capas inexistentes: {faltan}. Disponibles: {red.capas}")

    if a.estilo == "py3plex":
        bp.dibujar(red, top=a.top_paises, capas=capas, salida=a.salida, mostrar=not a.no_mostrar)
        print(f"Imagen guardada en: {a.salida}")
        return

    datos = preparar(red, capas, a.top_paises, a.top_aristas, a.tam_por, a.alpha, a.semilla)
    titulo = f"Red multicapa de comercio · {anio} · capas: {', '.join(capas)}"
    tam_txt = ("tamaño = PageRank multicapa del país en ese sector (supra-red con todos los sectores)"
               if a.tam_por == "pagerank" else "tamaño = comercio del país en ese sector")
    params = parametros(a.alpha, a.min_flujo, f"año {anio}", f"ω = {a.omega:g}",
                        f"top {a.top_paises} países por comercio en estas capas",
                        f"top {a.top_aristas} flujos por capa", tam_txt, "color = país")
    if a.estilo == "apilada":
        dibujar_apilada(datos, capas, titulo, params, a.salida, not a.no_mostrar)
    else:
        dibujar_paneles(datos, capas, titulo, params, a.salida, not a.no_mostrar)


if __name__ == "__main__":
    main()
