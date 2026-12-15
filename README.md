# Redes-de-comercio-HITS

**Hubs y autoridades en la red de comercio internacional: HITS ponderado, PageRank y una extensión multicapa (1995–2024)**

Roberto Ocelotzin López Aguirre y Enrique Vargas Bautista — Seminario de Matemáticas Aplicadas II, Facultad de Ciencias, UNAM.

![Red de comercio 2024 con HITS](img/red_hits.png)

## ¿De qué trata?

Analizamos la red de comercio internacional (*World Trade Network*, WTN) como una red compleja: cada **país es un nodo** y cada flujo comercial es una **arista dirigida del exportador al importador**, con peso igual al valor anual comerciado (miles de USD):

$$w_{ij} = \sum_k v_{ijk}$$

Con datos libres y balanceados de BACI (CEPII) replicamos el análisis de Deguchi et al. (2014), que usa el algoritmo **HITS ponderado** para identificar a los grandes exportadores e importadores, y lo extendemos con **PageRank** y con una **red multicapa** por sector de producto.

### Métricas

| Métrica | Columna | Interpretación |
|---|---|---|
| HITS hub | `hub` | Buen **exportador**: vende mucho a buenas autoridades |
| HITS autoridad | `autoridad` | Buen **importador**: compra mucho a buenos hubs |
| PageRank mercado | `pagerank` | Relevancia como **comprador** (recibe flujos de países relevantes), α = 0.85 |
| PageRank proveedor | `pagerank_prov` | Relevancia como **vendedor** (PageRank sobre la red invertida) |

Todas las métricas se normalizan para sumar 1, así que cada valor se lee como el % del total.

En la **red multicapa** (con `py3plex`) cada capa es un sector HS (maquinaria, minerales, químicos, transporte, …); cada país está acoplado con sus copias en las demás capas mediante aristas de peso ω = 0.1 (los pesos se reescalan para que la arista de comercio media valga 1). Sobre la supra-red se calculan HITS, PageRank y el *Multiplex PageRank* de Halu et al. (2013).

### Principales resultados

- El comercio mundial pasó de un sistema centrado en **Estados Unidos, Japón y Alemania** a uno **bipolar**: China como gran proveedor y Estados Unidos como gran mercado.
- **China** pasa de 5.8 % a 14.5 % como hub y es el primer exportador desde 2004; como proveedor (PageRank) rebasa a EUA en 2007.
- **Estados Unidos** es la autoridad dominante los 30 años (17–28 % del total).
- **México** sube de 4.7 % a 9.0 % y es el segundo hub en 2024, aunque PageRank lo coloca en el lugar 16 como proveedor: su posición depende fuertemente de EUA.
- **Hong Kong** aparece como segunda autoridad por su papel de reexportador.
- Por sector los patrones cambian: en **semiconductores** dominan Taiwán, China y Corea, y EUA deja de ser la autoridad principal; en **alimentos** China se vuelve el mayor comprador desde 2010.

| Métrica | 1995 | 2024 |
|---|---|---|
| Hub | JPN 12.1 %, CAN 10.6 %, USA 6.9 % | CHN 14.5 %, MEX 9.0 %, CAN 7.4 % |
| Autoridad | USA 19.6 %, DEU 5.9 % | USA 18.0 %, HKG 5.0 % |
| PR mercado | USA 11.6 %, DEU 7.7 % | USA 10.6 %, CHN 7.6 % |
| PR proveedor | USA 11.0 %, DEU 8.1 % | CHN 13.5 %, USA 7.3 % |

![Evolución de hubs](img/evolucion_hub.png)
![Evolución de autoridades](img/evolucion_autoridad.png)
![Red multicapa 2024](img/red_multicapa_2024.png)

## Datos: descarga de BACI

Los datos provienen de **BACI** (CEPII), comercio bilateral por producto (HS a 6 dígitos), anual y balanceado:

👉 https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37

1. Entra a la página, regístrate/inicia sesión (es gratis) y descarga la versión **HS92** (cubre 1995–2024), p. ej. `BACI_HS92_V202601.zip`.
2. Descomprime el `.zip`. Contiene:
   - `BACI_HS92_Y<año>_V<versión>.csv` — un archivo por año, con columnas `t, i, j, k, v, q` (año, exportador, importador, producto, valor en miles de USD, cantidad en toneladas).
   - `country_codes_V<versión>.csv` — tabla de códigos de país.
   - `product_codes_HS92_V<versión>.csv` — descripción de productos.
3. Organiza los archivos así (la carpeta `datos/` no se sube al repositorio, pesa varios GB):

```
Redes-de-comercio-HITS/
├── country_codes_V202601.csv
├── product_codes_HS92_V202601.csv
├── datos/
│   ├── BACI_HS92_Y1995_V202601.csv
│   ├── ...
│   └── BACI_HS92_Y2024_V202601.csv
└── *.py
```

Si usas otra versión de BACI o los códigos están en otra carpeta, indícalo con `--paises` y `--productos`.

### Características de la red

Con BACI HS92, versión V202601:

| Dato | Valor |
|---|---|
| **Periodo de observación** | 1995–2024 (30 años, una red por año) |
| **Número de países** | 213 en 1995 y 226 en 2024 (entre 213 y 227 por año; 232 distintos en todo el periodo) |
| **Número de productos** | 5,022 productos HS92 a 6 dígitos (5,017 comerciados en 1995 y 4,637 en 2024), agrupados en 97 capítulos HS y 21 sectores |
| **Número de aristas** | 19,015 en 1995 y 29,875 en 2024 (máximo de 32,690 en el periodo); cada arista es un flujo país → país con el valor sumado de todos los productos |
| **Número de capas** | 21 (una por sector HS) en la red multicapa por defecto; 97 con `--por capitulo`. La figura multicapa muestra las 4 de mayor valor: maquinaria, minerales, químicos y transporte |

Los archivos de BACI traen unos 5.0 millones de registros país–país–producto en 1995 y 10.6 millones en 2024.

## Instalación

Requiere Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy networkx matplotlib py3plex
pip install pyvis   # opcional, solo para la red interactiva (ver_red.py --interactivo)
```

## Uso

### Archivos

| Script | Qué hace |
|---|---|
| `baci_comun.py` | Módulo compartido (no se ejecuta): carga BACI, filtros de producto, construcción del grafo, PageRank y HITS |
| `calcular_relevancia.py` | **Paso lento**: calcula las métricas por año y selección de producto → `historial_relevancia.csv` |
| `graficar_relevancia.py` | Rankings y gráficas a partir del historial (no recalcula) |
| `ver_red.py` | Dibuja la red dirigida de un año (global o de un país) |
| `baci_py3plex.py` | Módulo de la red multicapa con `py3plex` |
| `pageRankMulticapa.py` | HITS/PageRank multicapa por año → `historial_multicapa.csv` |
| `ver_multicapa.py` | Dibuja la red multicapa de un año |
| `historial_relevancia.csv` | Resultados ya calculados (1995–2024), listos para graficar |

Todos los scripts tienen ayuda: `python <script>.py --help`.

### 1. Calcular las métricas

```bash
# Toda la red, 1995-2024
python calcular_relevancia.py --anios 1995-2024 --carpeta datos

# Comparar varias selecciones de producto en una sola pasada
python calcular_relevancia.py --anios 1995-2024 --carpeta datos \
    --comparar todos sector:maquinaria alimentos=sector:alimentos semiconductores=hs:8541,8542

# Un solo año, buscando productos por texto y descartando flujos < 1,000 kUSD
python calcular_relevancia.py --baci datos/BACI_HS92_Y2024_V202601.csv --buscar coffee --min-flujo 1000

# Ver los sectores HS disponibles
python calcular_relevancia.py --listar-sectores
```

Opciones de selección de producto: `--sector`, `--hs` (prefijos de 2, 4 o 6 dígitos), `--buscar` (texto en la descripción, en inglés) o `--comparar` (varias a la vez). Parámetros: `--alpha` (amortiguamiento de PageRank, 0.85 por defecto) y `--min-flujo`.

> Si solo quieres graficar, puedes saltarte este paso: el repositorio incluye `historial_relevancia.csv`.

### 2. Graficar

```bash
python graficar_relevancia.py ranking    --ordenar-por hub --top 30
python graficar_relevancia.py barras     --anio 2024 --top 15
python graficar_relevancia.py histograma --anio 2024 --metrica pagerank
python graficar_relevancia.py evolucion  --metrica hub --top 10 --salida img/evolucion_hub.png
python graficar_relevancia.py evolucion  --paises-lista USA CHN DEU MEX --metrica autoridad --eje posicion
python graficar_relevancia.py evolucion  --seleccion semiconductores --metrica hub
```

Usa `--historial <csv>` para leer otro historial y `--no-mostrar` para solo guardar la imagen.

### 3. Ver la red de un año

```bash
# Red global 2024: tamaño = hub, color = autoridad
python ver_red.py --anios 2024 --carpeta datos --tam-por hub --color-por autoridad --salida img/red_hits.png

# Red de un país (ego-red)
python ver_red.py --anios 1995 --carpeta datos --pais MEX
python ver_red.py --anios 2024 --carpeta datos --pais CHN --sector maquinaria

# Además genera un HTML interactivo (requiere pyvis)
python ver_red.py --anios 2024 --carpeta datos --hs 27 --interactivo
```

### 4. Red multicapa

```bash
# Métricas multicapa por año (capas = sectores HS, omega = 0.1)
python pageRankMulticapa.py --anios 1995-2024 --carpeta datos
python pageRankMulticapa.py --anios 2024 --carpeta datos --capas maquinaria transporte minerales quimicos
python pageRankMulticapa.py --anios 2024 --carpeta datos --por capitulo --omega 1

# El historial resultante se grafica igual que el de la red agregada
python graficar_relevancia.py evolucion --historial historial_multicapa.csv --metrica pagerank --eje posicion

# Dibujo de la red multicapa
python ver_multicapa.py --anios 2024 --carpeta datos --capas maquinaria minerales quimicos transporte
python ver_multicapa.py --anios 2024 --carpeta datos --estilo paneles --top-paises 25
```

## Limitaciones

- Los valores están en dólares nominales, sin ajustar por inflación.
- Los reexportadores (Hong Kong, Singapur) pueden sobreestimarse.
- Se usa el valor bruto de los flujos, no el valor agregado de cada país.

## Referencias

- Gaulier, G. y Zignago, S. (2010). *BACI: International Trade Database at the Product-Level.* CEPII.
- Kleinberg, J. (1999). *Authoritative sources in a hyperlinked environment.* JACM.
- Brin, S. y Page, L. (1998). *The anatomy of a large-scale hypertextual web search engine.*
- Serrano, M. Á. y Boguñá, M. (2003). *Topology of the World Trade Web.* Phys. Rev. E.
- Deguchi, T. et al. (2014). *Hubs and authorities in the world trade network using a weighted HITS algorithm.* PLoS ONE.
- Halu, A. et al. (2013). *Multiplex PageRank.* PLoS ONE.
- Newman, M. (2018). *Networks.* Oxford University Press.
