"""
baci_py3plex.py - Red de comercio MULTICAPA con py3plex, a partir de BACI (CEPII).

Capas = sectores HS (o capitulos HS de 2 digitos). Nodos = paises (ISO3), uno por capa:
cada nodo de py3plex es la pareja (ISO3, capa). Aristas:
  - intra-capa  (pais_a, capa) -> (pais_b, capa): exportacion, peso = valor comercial
  - inter-capa  (pais, capa1) <-> (pais, capa2): acoplamiento, peso = omega, type='coupling'

Los pesos se reescalan para que la arista media de comercio valga 1; asi omega se lee como
"fraccion de una arista de comercio tipica" (omega=0: capas desacopladas). Los valores
originales en miles de USD se guardan en el atributo 'v_kUSD' de cada arista.

Centralidades (todas devuelven tablas por pais):
  centralidad_supra()   HITS hub/autoridad y PageRank sobre la supra-adyacencia de py3plex,
                        sumados sobre las copias de cada pais (+ capa principal)
  pagerank_supra()      PageRank sobre la supra-adyacencia (py3plex), por pais y por capa
  multiplex_pagerank()  Multiplex PageRank de Halu et al. (2013), ecuaciones de py3plex (vectorizado)
  multirank()           MultiRank: ranking conjunto de paises y de capas (sectores)
  versatilidad()        versatilidad (centralidad de vector propio multicapa, De Domenico 2015)
  invertir()            red invertida (importador -> exportador), para metricas de proveedor
Estructura:
  tabla_por_capa()      PageRank/HITS de cada capa por separado (con baci_comun)
  similitud_capas()     Jaccard de aristas entre capas (py3plex.algorithms.layer_similarity)
  dibujar()             visualizacion 'diagonal' de py3plex con los N paises principales

Requiere: pip install py3plex   (probado con py3plex 2.0.93, networkx 3.x)

Ejemplo:
    from baci_comun import cargar_comercio, cargar_paises
    import baci_py3plex as bp
    df = cargar_comercio("BACI_HS92_Y2024_V202601.csv")
    paises = cargar_paises("country_codes_V202601.csv")
    red = bp.construir_multicapa(df, paises, por="sector", min_flujo=1000, omega=0.1)
    print(red.net)                                   # resumen de py3plex
    print(bp.centralidad_supra(red).head(20))
    nodos, capas = bp.multirank(red)
    print(capas)                                     # que sectores pesan mas en la red
    print(bp.similitud_capas(red).round(2))
    bp.dibujar(red, top=15, capas=["maquinaria", "minerales", "transporte"], salida="multicapa.png")
"""
import contextlib
import io
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from py3plex.core import multinet
from py3plex.algorithms.multilayer_algorithms.centrality import MultilayerCentrality
from py3plex.algorithms.multilayer_algorithms.multirank import multiplex_pagerank as _mpr, multirank as _mrank
from py3plex.algorithms.multilayer_algorithms.versatility import versatility as _vers
from py3plex.algorithms.layer_similarity import jaccard_layer_similarity

from baci_comun import SECTORES, anadir_relevancia, construir_grafo, tabla_relevancia

# capitulo HS (0-99) -> clave de sector
_SECTOR_DE_CAP = np.array([""] * 100, dtype=object)
for _clave, (_desc, _caps) in SECTORES.items():
    _SECTOR_DE_CAP[list(_caps)] = _clave


@dataclass
class RedMulticapa:
    net: object                    # py3plex multi_layer_network (dirigida)
    pares: pd.DataFrame            # capa, i, j, v (kUSD), w (peso reescalado)
    paises: pd.DataFrame           # tabla de paises de baci_comun.cargar_paises
    capas: list                    # nombres de capa, ordenados
    iso: list                      # ISO3 de todos los paises presentes (indice comun)
    omega: float
    escala: float                  # kUSD que equivalen a peso 1
    A: list = field(default_factory=list)   # una matriz N x N (csr) por capa, filas = exportador

    def resumen(self):
        n_intra = len(self.pares)
        return (f"{len(self.iso)} paises · {len(self.capas)} capas · {n_intra:,} aristas de comercio · "
                f"omega={self.omega:g} (1 = {self.escala:,.0f} miles USD)")


def etiquetar_capa(k, por="sector"):
    cap = np.asarray(k) // 10_000
    if por == "capitulo":
        return np.array([f"HS{c:02d}" for c in cap], dtype=object)
    if por == "sector":
        return _SECTOR_DE_CAP[cap]
    raise ValueError("por debe ser 'sector' o 'capitulo'")


def _iso3(paises, codigo):
    if codigo in paises.index and isinstance(paises.at[codigo, "country_iso3"], str):
        return paises.at[codigo, "country_iso3"]
    return str(codigo)


def construir_multicapa(df, paises, por="sector", min_flujo=0, omega=0.1, capas=None, verbose=False):
    """Crea la red multicapa de py3plex desde un DataFrame BACI (i, j, k, v)."""
    d = df[["i", "j", "k", "v"]]
    d = d.assign(capa=etiquetar_capa(d["k"].to_numpy(), por))
    if capas:
        d = d[d["capa"].isin(capas)]
    pares = d.groupby(["capa", "i", "j"], as_index=False)["v"].sum()
    pares = pares[(pares["i"] != pares["j"]) & (pares["v"] > 0)]
    if min_flujo:
        pares = pares[pares["v"] >= min_flujo]
    if pares.empty:
        raise ValueError("No quedan flujos con esos filtros.")
    escala = float(pares["v"].mean())
    pares = pares.assign(w=pares["v"] / escala).reset_index(drop=True)
    codigos = sorted(set(pares["i"]) | set(pares["j"]))
    a_iso = {c: _iso3(paises, c) for c in codigos}
    pares["iso_i"] = pares["i"].map(a_iso)
    pares["iso_j"] = pares["j"].map(a_iso)
    return _red_desde_pares(pares, paises, omega, escala, verbose)


def invertir(red, verbose=False):
    """La misma red multicapa con las aristas invertidas (importador -> exportador).
    PageRank sobre ella mide la relevancia como PROVEEDOR (como pagerank_prov en baci_comun)."""
    p = red.pares.rename(columns={"i": "j", "j": "i", "iso_i": "iso_j", "iso_j": "iso_i"})
    return _red_desde_pares(p[red.pares.columns], red.paises, red.omega, red.escala, verbose)


def _red_desde_pares(pares, paises, omega, escala, verbose=False):
    net = multinet.multi_layer_network(network_type="multilayer", directed=True, verbose=verbose)
    net.add_edges([{"source": a, "target": b, "source_type": c, "target_type": c,
                    "weight": w, "v_kUSD": v, "type": "comercio"}
                   for c, a, b, w, v in pares[["capa", "iso_i", "iso_j", "w", "v"]].itertuples(index=False)])

    if omega > 0:   # acoplamiento entre las copias que existen de cada pais
        replicas = {}
        for n, c in net.core_network.nodes():
            replicas.setdefault(n, []).append(c)
        net.add_edges([{"source": n, "target": n, "source_type": c1, "target_type": c2,
                        "weight": omega, "type": "coupling"}
                       for n, cs in replicas.items() for c1 in cs for c2 in cs if c1 != c2])

    lista_capas = sorted(pares["capa"].unique())
    iso = sorted(set(pares["iso_i"]) | set(pares["iso_j"]))
    pos = {p: k for k, p in enumerate(iso)}
    A = []
    for c in lista_capas:
        s = pares[pares["capa"] == c]
        A.append(sp.csr_matrix((s["w"].to_numpy(), (s["iso_i"].map(pos), s["iso_j"].map(pos))),
                               shape=(len(iso), len(iso))))
    return RedMulticapa(net, pares, paises, lista_capas, iso, omega, escala, A)


# --------------------------------------------------------------------------- #
# Utilidades internas
# --------------------------------------------------------------------------- #
def _nombre(red, iso3):
    m = red.paises[red.paises["country_iso3"] == iso3]
    return m["country_name"].iloc[0] if len(m) else iso3


def _por_pais(red, valores):
    """valores: {(iso3, capa): x} -> DataFrame por pais con la suma y la capa de mayor valor."""
    s = pd.Series(valores)
    s.index = pd.MultiIndex.from_tuples(s.index, names=["iso3", "capa"])
    total = s.groupby(level="iso3").sum()
    principal = s.groupby(level="iso3").idxmax().map(lambda t: t[1])
    return total, principal


def _supra(red):
    """Supra-adyacencia de py3plex (csr) y el orden de sus filas como (iso3, capa)."""
    M = red.net.get_supra_adjacency_matrix(mtype="sparse")
    orden = list(red.net.core_network.nodes())     # mismo orden que usa py3plex al codificar
    return sp.csr_matrix(M, dtype=float), orden


def _hits(M):
    """HITS ponderado = vectores singulares principales de M (hubs = u, autoridades = v).
    Equivale a nx.hits pero en disperso, sin pasar por una matriz densa."""
    u, _, vt = svds(M, k=1, tol=1e-10, random_state=0)
    h, a = np.abs(u[:, 0]), np.abs(vt[0])
    return h / h.sum(), a / a.sum()


# --------------------------------------------------------------------------- #
# Centralidades
# --------------------------------------------------------------------------- #
def centralidad_supra(red, alpha=0.85):
    """HITS (hub, autoridad) y PageRank sobre la supra-adyacencia (aristas de comercio +
    acoplamiento). PageRank viene de MultilayerCentrality de py3plex; HITS se calcula en
    disperso con la misma matriz (la version de py3plex la convierte a densa y es lenta).
    Cada metrica suma 1 sobre todas las copias; aqui se agrega por pais."""
    M, orden = _supra(red)
    h, a = _hits(M)
    hub, capa_hub = _por_pais(red, dict(zip(orden, h)))
    aut, capa_aut = _por_pais(red, dict(zip(orden, a)))
    pr_dict = MultilayerCentrality(red.net).pagerank_centrality(damping=alpha, max_iter=2000, tol=1e-10)
    pr, _ = _por_pais(red, pr_dict)
    t = pd.DataFrame({"hub": hub, "autoridad": aut, "pagerank": pr,
                      "capa_hub_principal": capa_hub, "capa_autoridad_principal": capa_aut})
    t.insert(0, "pais", [_nombre(red, x) for x in t.index])
    return t.sort_values("hub", ascending=False).rename_axis("iso3").reset_index()


def pagerank_supra(red, alpha=0.85):
    """PageRank multicapa sobre la supra-adyacencia (MultilayerCentrality.pagerank_centrality de
    py3plex): un caminante sigue flujos de comercio dentro de un sector y salta a la copia del
    mismo pais en otro sector con peso omega. Devuelve (tabla por pais, tabla pais x capa).
    Ojo: el salto aleatorio (1 - alpha) es uniforme sobre las copias (pais, capa), asi que cada
    sector recibe una parte de la masa proporcional a su numero de paises, no a su valor."""
    pr = MultilayerCentrality(red.net).pagerank_centrality(damping=alpha, max_iter=2000, tol=1e-10)
    s = pd.Series(pr)
    s.index = pd.MultiIndex.from_tuples(s.index, names=["iso3", "capa"])
    por_capa = s.unstack("capa").reindex(index=red.iso, columns=red.capas).fillna(0.0)
    nodos = pd.DataFrame({"pais": [_nombre(red, x) for x in red.iso], "pagerank_supra": por_capa.sum(axis=1)},
                         index=pd.Index(red.iso, name="iso3"))
    return nodos.sort_values("pagerank_supra", ascending=False).reset_index(), por_capa


def _mpr_vectorizado(A, alpha, variante, c, c1, c2, eps=1e-12, tol=1e-10, max_iter=2000):
    """Mismas ecuaciones que py3plex...multirank.multiplex_pagerank, pero con operaciones
    matriciales dispersas (la version de py3plex usa tres bucles de Python: O(iter*L*N^2))."""
    N, L = A[0].shape[0], len(A)
    P = []
    for m in A:
        rs = np.asarray(m.sum(axis=1)).ravel()
        rs[rs == 0] = 1
        P.append((sp.diags(1 / rs) @ m).T.tocsr())          # P^T: columna j -> fila i
    r = np.ones((N, L)) / N
    for _ in range(max_iter):
        entrante = np.column_stack([P[l] @ r[:, l] for l in range(L)])
        base = (1 - alpha) / N + alpha * entrante
        otros_sum = r.sum(axis=1, keepdims=True) - r
        otros_log = np.log(r + eps).sum(axis=1, keepdims=True) - np.log(r + eps)
        if variante == "neutral":
            F = 1.0
        elif variante == "additive":
            F = 1 + c * otros_sum
        elif variante == "multiplicative":
            F = np.exp(c * otros_log)
        elif variante == "combined":
            F = (1 + c1 * otros_sum) * np.exp(c2 * otros_log)
        else:
            raise ValueError("variante: neutral | additive | multiplicative | combined")
        nuevo = base * F
        tot = nuevo.sum(axis=0)
        nuevo = np.where(tot > 0, nuevo / np.where(tot > 0, tot, 1), 1 / N)
        cambio = np.linalg.norm(r - nuevo)
        r = nuevo
        if cambio < tol:
            break
    return {"node_scores": r.sum(axis=1), "replica_scores": r}


def multiplex_pagerank(red, variante="additive", c=1.0, c1=1.0, c2=1.0, alpha=0.85, invertir=False,
                       usar_py3plex=False):
    """Multiplex PageRank (Halu et al. 2013) con las ecuaciones de py3plex. variante: neutral |
    additive | multiplicative | combined. invertir=True usa la red invertida (relevancia como
    proveedor, como pagerank_prov en baci_comun).
    usar_py3plex=True llama a la funcion original de py3plex (identica pero muy lenta: ~40 s con
    200 paises y 21 sectores, minutos con 97 capitulos); por defecto se usa la version vectorizada.
    Devuelve (tabla por pais, tabla pais x capa). El total por pais se divide entre el numero de
    capas para que sume 1."""
    A = [m.T.tocsr() if invertir else m for m in red.A]
    if usar_py3plex:
        r = _mpr([m.toarray() for m in A], alpha=alpha, variant=variante, c=c, c1=c1, c2=c2,
                 max_iter=2000, tol=1e-10)
    else:
        r = _mpr_vectorizado(A, alpha, variante, c, c1, c2)
    nodos = pd.DataFrame({"pais": [_nombre(red, x) for x in red.iso],
                          "pagerank_multiplex": r["node_scores"] / len(red.capas)},
                         index=pd.Index(red.iso, name="iso3"))
    replicas = pd.DataFrame(r["replica_scores"], index=pd.Index(red.iso, name="iso3"), columns=red.capas)
    return nodos.sort_values("pagerank_multiplex", ascending=False).reset_index(), replicas


def multirank(red, alpha=0.85):
    """MultiRank de py3plex: puntua a la vez paises y capas. La puntuacion de capa indica
    que sectores concentran la actividad de los paises mas centrales.
    Devuelve (tabla de paises, Serie de capas)."""
    acople = np.full((len(red.capas), len(red.capas)), red.omega)
    np.fill_diagonal(acople, 1.0)
    x, y = _mrank([m.toarray() for m in red.A], alpha=alpha, interlayer_coupling=acople, max_iter=2000, tol=1e-10)
    nodos = pd.DataFrame({"iso3": red.iso, "pais": [_nombre(red, i) for i in red.iso], "multirank": x})
    capas = pd.Series(y, index=pd.Index(red.capas, name="capa"), name="multirank_capa")
    return (nodos.sort_values("multirank", ascending=False).reset_index(drop=True),
            capas.sort_values(ascending=False))


def versatilidad(red, simetrizar=True):
    """Versatilidad (vector propio de la supra-adyacencia, contraido sobre capas) de py3plex.
    En redes dirigidas el vector propio puede no estar bien definido; por defecto se usa
    W + W^T (comercio total, sin direccion). Devuelve (tabla por pais, tabla pais x capa)."""
    A = [(m + m.T).tocsr() if simetrizar else m for m in red.A]
    v, X = _vers(A, red.omega, return_layer_scores=True, normalize="l1", use_scipy_eigs=True)
    nodos = pd.DataFrame({"iso3": red.iso, "pais": [_nombre(red, i) for i in red.iso], "versatilidad": v})
    por_capa = pd.DataFrame(X, index=pd.Index(red.iso, name="iso3"), columns=red.capas)
    return nodos.sort_values("versatilidad", ascending=False).reset_index(drop=True), por_capa


# --------------------------------------------------------------------------- #
# Estructura por capa
# --------------------------------------------------------------------------- #
def tabla_por_capa(red, alpha=0.85):
    """PageRank y HITS de cada capa por separado (mismas metricas que baci_comun), tabla larga."""
    out = []
    for c in red.capas:
        s = red.pares[red.pares["capa"] == c][["i", "j", "v"]]
        G = construir_grafo(s, red.paises)
        anadir_relevancia(G, alpha)
        t = tabla_relevancia(G, "pagerank")
        t.insert(0, "capa", c)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def similitud_capas(red, elemento="edges", usar_py3plex=False):
    """Matriz capa x capa de Jaccard sobre pares exportador->importador ('edges') o sobre paises
    presentes ('nodes'). Con usar_py3plex=True llama a jaccard_layer_similarity de py3plex para
    cada par de capas (mismo resultado, pero recorre toda la red en cada par: ~8 s con 21
    sectores y mucho mas con 97 capitulos); por defecto arma los conjuntos una sola vez."""
    if usar_py3plex:
        M = pd.DataFrame(1.0, index=red.capas, columns=red.capas)
        for k, a in enumerate(red.capas):
            for b in red.capas[k + 1:]:
                M.loc[a, b] = M.loc[b, a] = jaccard_layer_similarity(red.net, a, b, element=elemento)
        return M
    if elemento == "edges":
        conj = {c: set(zip(g["iso_i"], g["iso_j"])) for c, g in red.pares.groupby("capa")}
    else:
        conj = {c: set(g["iso_i"]) | set(g["iso_j"]) for c, g in red.pares.groupby("capa")}
    M = pd.DataFrame(1.0, index=red.capas, columns=red.capas)
    for k, a in enumerate(red.capas):
        for b in red.capas[k + 1:]:
            u = len(conj[a] | conj[b])
            M.loc[a, b] = M.loc[b, a] = len(conj[a] & conj[b]) / u if u else 0.0
    return M


# --------------------------------------------------------------------------- #
# Visualizacion
# --------------------------------------------------------------------------- #
def dibujar(red, top=15, capas=None, salida="multicapa.png", estilo="diagonal", mostrar=False):
    """Dibuja con py3plex una sub-red: los 'top' paises por comercio total y las capas pedidas
    (por defecto las 4 de mayor valor). Con muchas capas/paises el dibujo es ilegible."""
    import matplotlib.pyplot as plt

    if capas is None:
        capas = list(red.pares.groupby("capa")["v"].sum().nlargest(4).index)
    comercio = pd.concat([red.pares.groupby("iso_i")["v"].sum(), red.pares.groupby("iso_j")["v"].sum()])
    elegidos = set(comercio.groupby(level=0).sum().nlargest(top).index)
    s = red.pares[red.pares["capa"].isin(capas) & red.pares["iso_i"].isin(elegidos)
                  & red.pares["iso_j"].isin(elegidos)]
    sub = multinet.multi_layer_network(network_type="multilayer", directed=True, verbose=False)
    sub.add_edges([{"source": a, "target": b, "source_type": c, "target_type": c, "weight": w}
                   for c, a, b, w in s[["capa", "iso_i", "iso_j", "w"]].itertuples(index=False)])
    nodos = list(sub.core_network.nodes())
    sub.add_edges([{"source": n, "target": n, "source_type": c1, "target_type": c2, "type": "coupling"}
                   for (n, c1) in nodos for (m, c2) in nodos if n == m and c1 < c2])
    fig, ax = plt.subplots(figsize=(14, 9))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sub.visualize_network(style=estilo, axis=ax, show=False, verbose=False)
    ax.set_title(f"Red multicapa de comercio · capas: {', '.join(capas)} · top {top} países por comercio\n"
                 f"{len(s):,} flujos · líneas entre capas = mismo país", fontsize=11)
    fig.savefig(salida, dpi=150, bbox_inches="tight")
    if mostrar:
        plt.show()
    plt.close(fig)
    return salida
