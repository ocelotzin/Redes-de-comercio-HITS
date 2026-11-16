#!/usr/bin/env python3
"""
calcular_pagerank_multicapa.py - PageRank MULTICAPA por anio con py3plex (capas = sectores HS
o capitulos HS) y guarda un historial compatible con graficar_relevancia.py.

Metricas por pais (cada una suma 1):
  pagerank            PageRank multicapa como MERCADO: caminante aleatorio sobre la supra-red de
                      py3plex que sigue flujos dentro de un sector y salta entre sectores (omega)
  pagerank_prov       lo mismo sobre la red invertida: relevancia como PROVEEDOR
  hub, autoridad      HITS sobre la misma supra-red
  pagerank_halu       Multiplex PageRank de Halu et al. (2013) como mercado (--variante, --c)
  pagerank_halu_prov  idem como proveedor
Aparte (*_capas.csv): el PageRank de cada pais en cada capa, para ver en que sector es relevante.

Ejemplos:
  python calcular_pagerank_multicapa.py --anios 1995-2024 --carpeta datos
  python calcular_pagerank_multicapa.py --anios 2024 --carpeta datos --por capitulo --omega 1
  python calcular_pagerank_multicapa.py --anios 2000-2024 --carpeta datos --capas maquinaria transporte minerales
  python calcular_pagerank_multicapa.py --baci BACI_HS92_Y2024_V202601.csv --variante neutral

Despues (sin cambios en graficar_relevancia.py):
  python graficar_relevancia.py ranking   --historial historial_multicapa.csv --ordenar-por pagerank
  python graficar_relevancia.py evolucion --historial historial_multicapa.csv --metrica pagerank --eje posicion
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

import baci_py3plex as bp
from baci_comun import args_datos, cargar_comercio, cargar_paises, localizar_archivos


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args_datos(p)
    m = p.add_argument_group("red multicapa")
    m.add_argument("--por", choices=["sector", "capitulo"], default="sector",
                   help="Que es una capa: sector HS (21) o capitulo HS de 2 digitos (~97)")
    m.add_argument("--capas", nargs="+", metavar="CAPA",
                   help="Solo estas capas (p.ej. maquinaria transporte, o HS27 HS84 con --por capitulo)")
    m.add_argument("--omega", type=float, default=0.1,
                   help="Acoplamiento entre capas, en unidades de flujo medio (default 0.1; 0 = desacopladas)")
    m.add_argument("--min-flujo", type=float, default=0, help="Descarta flujos pais->pais por capa menores (kUSD)")
    r = p.add_argument_group("PageRank")
    r.add_argument("--alpha", type=float, default=0.85, help="Amortiguamiento (default 0.85)")
    r.add_argument("--variante", choices=["neutral", "additive", "multiplicative", "combined"], default="additive",
                   help="Variante del Multiplex PageRank de Halu (columna pagerank_halu; default additive)")
    r.add_argument("--c", type=float, default=1.0, help="Intensidad del acoplamiento de Halu (default 1)")
    r.add_argument("--c1", type=float, default=1.0, help="Parte aditiva de la variante combined")
    r.add_argument("--c2", type=float, default=1.0, help="Parte multiplicativa de la variante combined")
    p.add_argument("--salida", default="historial_multicapa.csv", help="CSV de salida")
    return p.parse_args()


def calcular_anio(red, a):
    inv = bp.invertir(red)
    kw = dict(variante=a.variante, c=a.c, c1=a.c1, c2=a.c2, alpha=a.alpha)

    pr_m, capa_m = bp.pagerank_supra(red, a.alpha)
    pr_p, capa_p = bp.pagerank_supra(inv, a.alpha)
    halu_m, hcapa_m = bp.multiplex_pagerank(red, **kw)
    halu_p, hcapa_p = bp.multiplex_pagerank(red, invertir=True, **kw)
    hits = bp.centralidad_supra(red, a.alpha)

    t = (pr_m.rename(columns={"pagerank_supra": "pagerank"})
         .merge(pr_p[["iso3", "pagerank_supra"]].rename(columns={"pagerank_supra": "pagerank_prov"}), on="iso3")
         .merge(hits[["iso3", "hub", "autoridad"]], on="iso3")
         .merge(halu_m[["iso3", "pagerank_multiplex"]].rename(columns={"pagerank_multiplex": "pagerank_halu"}),
                on="iso3")
         .merge(halu_p[["iso3", "pagerank_multiplex"]].rename(columns={"pagerank_multiplex": "pagerank_halu_prov"}),
                on="iso3"))
    exp = red.pares.groupby("iso_i")["v"].sum()
    imp = red.pares.groupby("iso_j")["v"].sum()
    t["exportaciones_kUSD"] = t["iso3"].map(exp).fillna(0)
    t["importaciones_kUSD"] = t["iso3"].map(imp).fillna(0)
    t["comercio_total_kUSD"] = t["exportaciones_kUSD"] + t["importaciones_kUSD"]
    t["balanza_kUSD"] = t["exportaciones_kUSD"] - t["importaciones_kUSD"]
    t["balanza_rel"] = (t["balanza_kUSD"] / t["comercio_total_kUSD"]).fillna(0)
    # sector donde el pais pesa mas, en proporcion al tamano de cada sector en la metrica
    t["capa_mercado_principal"] = t["iso3"].map((capa_m / capa_m.sum()).idxmax(axis=1))
    t["capa_proveedor_principal"] = t["iso3"].map((capa_p / capa_p.sum()).idxmax(axis=1))
    for m in ["pagerank", "pagerank_prov", "hub", "autoridad", "pagerank_halu", "pagerank_halu_prov"]:
        t[f"rank_{m}"] = t[m].rank(ascending=False, method="min").astype(int)
    t = t.sort_values("pagerank", ascending=False).reset_index(drop=True)
    t.insert(0, "posicion_pagerank", t.index + 1)

    capas = pd.concat({"pagerank_capa": capa_m, "pagerank_prov_capa": capa_p,
                       "pagerank_halu_capa": hcapa_m, "pagerank_halu_prov_capa": hcapa_p}, axis=1)
    capas = capas.stack(level=1, future_stack=True).rename_axis(["iso3", "capa"]).reset_index()
    return t, capas


def main():
    a = parse_args()
    if not Path(a.paises).exists():
        sys.exit(f"No encuentro el archivo: {a.paises} (usa --paises)")
    paises = cargar_paises(a.paises)
    archivos = localizar_archivos(a)
    anios = sorted(archivos)
    nombre_sel = (f"multicapa por {a.por}" + (f" [{', '.join(a.capas)}]" if a.capas else "") + f" · ω={a.omega:g}")

    tablas, capas_largo = [], []
    for y in anios:
        print(f"[{y}] cargando {archivos[y].name} ...")
        df = cargar_comercio(archivos[y])
        try:
            red = bp.construir_multicapa(df, paises, por=a.por, min_flujo=a.min_flujo, omega=a.omega, capas=a.capas)
        except ValueError as e:
            print(f"   [aviso] {e}")
            continue
        del df
        print("   " + red.resumen())
        t, capas = calcular_anio(red, a)
        if t["pagerank_halu"].max() > 0.99:
            print(f"   [aviso] Halu '{a.variante}' colapso en un solo pais; prueba --variante neutral o un --c menor.")
        for d in (t, capas):
            d.insert(0, "anio", y)
        t.insert(1, "seleccion", nombre_sel)
        t["alpha"], t["min_flujo_kUSD"], t["omega"] = a.alpha, a.min_flujo, a.omega
        t["variante_halu"], t["c_halu"] = a.variante, a.c
        tablas.append(t)
        capas_largo.append(capas)
        top = ", ".join(f"{r.iso3} {r.pagerank * 100:.1f}%" for r in t.head(5).itertuples())
        print(f"   top PageRank multicapa (mercado): {top}")

    if not tablas:
        sys.exit("No quedaron datos.")
    hist = pd.concat(tablas, ignore_index=True)
    hist.to_csv(a.salida, index=False)
    ruta_capas = Path(a.salida).with_name(Path(a.salida).stem + "_capas.csv")
    pd.concat(capas_largo, ignore_index=True).to_csv(ruta_capas, index=False)
    print(f"\nGuardado: {a.salida}  ({len(hist):,} filas | {len(tablas)} anio(s) | {nombre_sel})")
    print(f"PageRank por pais y capa: {ruta_capas}")
    print(f"Siguiente paso: python graficar_relevancia.py ranking --historial {a.salida}")


if __name__ == "__main__":
    main()
