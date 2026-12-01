"""Estilo común de las figuras (plantilla GeoOcean): fondo blanco, minimalista, azul de la plantilla + acentos.

Uso en cada notebook:
    from utils.estilo import *
    estilo(base=10)          # tamaño de letra base (10 notebooks normales, 12–14 figuras de diapositiva)

Colores (mismos nombres que antes, para no tocar el código de las figuras):
    TINTA   observado / texto            AZUL    modelo, emulador, color principal
    NARANJA acento (f, lo que se destaca) VERDE   acento secundario (menta de la plantilla)
    ARENA   acento terciario (arena)      LAVANDA relleno suave
    GRIS    referencias, umbrales         FONDO   blanco            GRID  rejilla
Mapas: cmap "azules" (secuencial, blanco → azul de la plantilla); diferencias: "RdBu_r".
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl

TINTA = "#1F2430"
AZUL = "#4F63AF"
NARANJA = "#D9822B"
VERDE = "#5FB8A0"
ARENA = "#E9C46A"
LAVANDA = "#A9B2DA"
GRIS = "#8A90A0"
FONDO = "#FFFFFF"
GRID = "#E6E8EE"

AZULES = LinearSegmentedColormap.from_list("azules", ["#FFFFFF", "#C9CFEA", AZUL, "#1E2A5E"])
try:
    mpl.colormaps.register(AZULES)
except ValueError:          # ya registrado (al reimportar)
    pass

__all__ = ["TINTA", "AZUL", "NARANJA", "VERDE", "ARENA", "LAVANDA", "GRIS", "FONDO", "GRID", "AZULES", "estilo"]

#### Leyendas fuera del eje: se sustituye Axes.legend para que todas las leyendas vayan debajo (o encima) del eje,
#### sin tocar el código de las figuras. Ignora loc/bbox_to_anchor de la llamada. Para dejar una dentro: ax.legend(..., dentro=True)
from matplotlib.axes import Axes
_legend_original = getattr(Axes, "_legend_original", Axes.legend)
Axes._legend_original = _legend_original
_LEYENDA = {"pos": "debajo", "max_col": 4}


def _legend_fuera(self, *args, dentro=False, **kw):
    if dentro or _LEYENDA["pos"] is None:
        return _legend_original(self, *args, **kw)
    for k in ("loc", "bbox_to_anchor", "borderaxespad"):
        kw.pop(k, None)
    if "ncol" not in kw and "ncols" not in kw:
        n = len(args[-1]) if args else len(self.get_legend_handles_labels()[1])
        kw["ncol"] = max(1, min(n, _LEYENDA["max_col"]))
    if _LEYENDA["pos"] == "arriba":
        kw.update(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.3)
    else:                                   # debajo: deja sitio para las etiquetas y el título del eje x
        kw.update(loc="upper center", bbox_to_anchor=(0.5, 0.0), borderaxespad=3.6)            # deja sitio a las etiquetas del eje x y su título
    kw.setdefault("frameon", False)
    return _legend_original(self, *args, **kw)


Axes.legend = _legend_fuera


def estilo(base=10, leyenda="debajo", max_col=4):
    """Aplica el estilo a matplotlib.
    base: tamaño de letra de referencia. leyenda: "debajo", "arriba" o None (dentro, como matplotlib por defecto).
    max_col: columnas máximas de la leyenda (las entradas se reparten en filas si hay más)."""
    _LEYENDA.update(pos=leyenda, max_col=max_col)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Aptos", "Arial", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": base + 1, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": base, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "text.color": TINTA, "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.edgecolor": "#B8BCC6", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
        "legend.frameon": False, "lines.linewidth": 1.6,
        "axes.prop_cycle": mpl.cycler(color=[AZUL, NARANJA, VERDE, TINTA, ARENA, LAVANDA, GRIS]),
        "image.cmap": "azules",
        "axes.titlepad": base * 2.4 if leyenda == "arriba" else 6.0,   # con la leyenda encima, el título sube
    })
