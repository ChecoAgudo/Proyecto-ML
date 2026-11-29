"""
modelo_ns.py  (Aprendizaje no supervisado)
------------------------------------------
Agrupa las hojas por parecido visual SIN usar las etiquetas.

"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from PIL import Image
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
)

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_MODELO_NS = RAIZ_PROYECTO / "models_saved" / "modelo_ns.joblib"

SEMILLA = 42

# Constantes de extraccion (fijas; ver la guia)
BINS_H, BINS_S, BINS_V = 16, 8, 8          # bins de los histogramas HSV
HOG_ORIENTACIONES = 9                      # direcciones de borde
HOG_CELDA = 16                             # pixeles por celda
HOG_BLOQUE = 2                             # celdas por bloque

# Colores de la interfaz
C_FONDO, C_TARJETA, C_ROJO, C_TEXTO, C_VERDE = "#0D0D0D", "#18181B", "#E11D48", "#FAFAFA", "#10B981"
# Paleta de los grupos (distinta a la de las clases a proposito: un grupo no es una clase)
PALETA_GRUPOS = ["#38BDF8", "#A78BFA", "#F472B6", "#FACC15", "#2DD4BF",
                 "#FB923C", "#818CF8", "#E5E7EB", "#84CC16", "#F87171"]


# ---------------------------------------------------------------------------
# 1. EXTRACCION DE CARACTERISTICAS
# ---------------------------------------------------------------------------

def extraer_color_hsv(img: Image.Image, img_size=128) -> np.ndarray:
    """Histogramas normalizados de H, S y V concatenados (16 + 8 + 8 = 32 valores)."""
    a = np.asarray(img.convert("RGB").resize((img_size, img_size)).convert("HSV"))
    partes = []
    for canal, bins in zip(range(3), (BINS_H, BINS_S, BINS_V)):
        h, _ = np.histogram(a[..., canal], bins=bins, range=(0, 256))
        partes.append(h / a[..., canal].size)
    return np.concatenate(partes).astype(np.float32)


def extraer_hog(img: Image.Image, img_size=128) -> np.ndarray:
    """Descriptor HOG de la imagen en escala de grises."""
    g = np.asarray(img.convert("RGB").resize((img_size, img_size)).convert("L"), dtype=np.float32) / 255.0
    return hog(g, orientations=HOG_ORIENTACIONES,
               pixels_per_cell=(HOG_CELDA, HOG_CELDA),
               cells_per_block=(HOG_BLOQUE, HOG_BLOQUE),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def extraer_caracteristicas(img: Image.Image, img_size=128):
    """Devuelve (vector_color, vector_hog) de UNA imagen."""
    return extraer_color_hsv(img, img_size), extraer_hog(img, img_size)


def extraer_lote(rutas, img_size=128, callback=None):
    """
    Extrae color y HOG de una lista de imagenes.
    Devuelve (matriz_color [n,32], matriz_hog [n,d]).
    callback(i, n) se llama cada 10 imagenes (para la barra de progreso).
    """
    filas_c, filas_h = [], []
    n = len(rutas)
    for i, r in enumerate(rutas, 1):
        img = Image.open(r).convert("RGB")
        c, h = extraer_caracteristicas(img, img_size)
        filas_c.append(c)
        filas_h.append(h)
        if callback and (i % 10 == 0 or i == n):
            callback(i, n)
    return np.vstack(filas_c), np.vstack(filas_h)


# ---------------------------------------------------------------------------
# 2-3. ESTANDARIZAR Y REDUCIR (PCA)
# ---------------------------------------------------------------------------

def _armar_matriz(Xc, Xh, usar):
    """
    Une las caracteristicas elegidas. 'usar' = "color", "forma" o "ambas".
    Cada grupo recibe un peso 1/sqrt(dimension) para que, al usar ambas,
    el HOG (cientos de valores) no tape al color (32 valores).
    """
    partes, pesos = [], []
    if usar in ("color", "ambas"):
        partes.append(Xc)
        pesos.append(np.full(Xc.shape[1], 1.0 / np.sqrt(Xc.shape[1])))
    if usar in ("forma", "ambas"):
        partes.append(Xh)
        pesos.append(np.full(Xh.shape[1], 1.0 / np.sqrt(Xh.shape[1])))
    return np.hstack(partes), np.concatenate(pesos)


def _preprocesar(Xc, Xh, usar, varianza):
    """Estandariza, pondera y aplica PCA. Devuelve un dict con los objetos y Z."""
    X, pesos = _armar_matriz(Xc, Xh, usar)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X) * pesos
    pca = PCA(svd_solver="full", random_state=SEMILLA).fit(Xs)
    acum = np.cumsum(pca.explained_variance_ratio_)
    n_comp = int(np.searchsorted(acum, varianza) + 1)
    n_comp = max(2, min(n_comp, len(acum)))
    Z = pca.transform(Xs)[:, :n_comp]
    return {"scaler": scaler, "pesos": pesos, "pca": pca, "n_comp": n_comp, "Z": Z,
            "varianza_conservada": float(acum[n_comp - 1]),
            "var_2d": pca.explained_variance_ratio_[:2].astype(float)}


# ---------------------------------------------------------------------------
# 4-5. K-MEANS Y EVALUACION
# ---------------------------------------------------------------------------

def _silueta(Z, etiquetas, max_muestra=3000):
    if len(np.unique(etiquetas)) < 2 or len(Z) < 3:
        return float("nan")
    muestra = min(len(Z), max_muestra)
    return float(silhouette_score(Z, etiquetas, sample_size=muestra if muestra < len(Z) else None,
                                  random_state=SEMILLA))


def analizar_k(Xc, Xh, usar, varianza, k_min=2, k_max=8, n_init=5):
    """
    Prueba varios valores de k para ayudar a elegirlo.
    Devuelve (ks, inercias, siluetas, k_sugerido). El k sugerido es el de mayor
    silueta; es solo una guia.
    """
    p = _preprocesar(Xc, Xh, usar, varianza)
    ks = list(range(k_min, min(k_max, len(p["Z"]) - 1) + 1))
    inercias, siluetas = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=SEMILLA).fit(p["Z"])
        inercias.append(float(km.inertia_))
        siluetas.append(_silueta(p["Z"], km.labels_, max_muestra=2000))
    k_sugerido = ks[int(np.nanargmax(siluetas))]
    return ks, inercias, siluetas, k_sugerido


def agrupar(Xc, Xh, y_real, rutas, k, usar="ambas", varianza=0.90, n_init=10, img_size=128, guardar=True):
    """
    Pipeline completo. 'y_real' (indices de clase) solo se usa para EVALUAR.
    Devuelve un diccionario con todo lo necesario para mostrar resultados y
    asignar hojas nuevas; tambien lo guarda en models_saved/modelo_ns.joblib.
    """
    y_real = np.asarray(y_real)
    n_clases = int(y_real.max()) + 1
    p = _preprocesar(Xc, Xh, usar, varianza)
    Z = p["Z"]
    km = KMeans(n_clusters=k, n_init=n_init, random_state=SEMILLA).fit(Z)
    etiquetas = km.labels_

    cont = np.zeros((k, n_clases), dtype=int)
    for g, c in zip(etiquetas, y_real):
        cont[g, c] += 1

    representantes, dist_miembros = {}, {}
    for g in range(k):
        idx = np.where(etiquetas == g)[0]
        d = np.linalg.norm(Z[idx] - km.cluster_centers_[g], axis=1)
        orden = np.argsort(d)
        representantes[g] = idx[orden][:12].tolist()
        dist_miembros[g] = np.sort(d)

    res = {
        "cfg": {"k": int(k), "usar": usar, "varianza": float(varianza), "n_init": int(n_init),
                "img_size": int(img_size), "n_imagenes": int(len(Z))},
        "metricas": {
            "silueta": _silueta(Z, etiquetas),
            "ari": float(adjusted_rand_score(y_real, etiquetas)),
            "nmi": float(normalized_mutual_info_score(y_real, etiquetas)),
            "pureza": float(cont.max(axis=1).sum() / len(y_real)),
            "inercia": float(km.inertia_),
            "n_componentes": int(p["n_comp"]),
            "varianza_conservada": p["varianza_conservada"],
            "n_caracteristicas": int(p["scaler"].n_features_in_),
        },
        "contingencia": cont,
        "coords2d": Z[:, :2].copy(),
        "centroides2d": km.cluster_centers_[:, :2].copy(),
        "var_2d": p["var_2d"],
        "etiquetas": etiquetas.copy(),
        "y_real": y_real.copy(),
        "rutas": [str(Path(r).resolve().relative_to(RAIZ_PROYECTO).as_posix()) if _es_relativa(r) else str(r)
                  for r in rutas],
        "representantes": representantes,
        "dist_miembros": dist_miembros,
        "modelo": {"scaler": p["scaler"], "pesos": p["pesos"], "pca": p["pca"],
                   "n_comp": p["n_comp"], "kmeans": km, "usar": usar, "img_size": int(img_size)},
    }
    if guardar:
        guardar_resultado(res)
    return res


def _es_relativa(r):
    try:
        Path(r).resolve().relative_to(RAIZ_PROYECTO)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# HOJAS NUEVAS
# ---------------------------------------------------------------------------

def asignar_imagen(res, img: Image.Image):
    """
    Asigna una hoja nueva a un grupo usando el MISMO preprocesamiento del entrenamiento.
    Devuelve dict: grupo, distancia al centro, percentil de cercania entre los miembros
    del grupo (0 = justo en el centro, 100 = mas lejos que todos) y coordenadas 2D.
    """
    m = res["modelo"]
    c, h = extraer_caracteristicas(img, m["img_size"])
    X, _ = _armar_matriz(c[None, :], h[None, :], m["usar"])
    Z = m["pca"].transform(m["scaler"].transform(X) * m["pesos"])[:, :m["n_comp"]]
    km = m["kmeans"]
    d_todos = np.linalg.norm(km.cluster_centers_ - Z[0], axis=1)
    g = int(np.argmin(d_todos))
    dm = res["dist_miembros"][g]
    percentil = float(100.0 * np.mean(dm <= d_todos[g]))
    return {"grupo": g, "distancia": float(d_todos[g]), "percentil": percentil, "z2d": Z[0, :2].copy()}


def composicion_grupo(res, g):
    """Fraccion de cada clase real dentro del grupo g (suma 1)."""
    fila = res["contingencia"][g].astype(float)
    return fila / max(fila.sum(), 1.0)


# ---------------------------------------------------------------------------
# GUARDAR / CARGAR
# ---------------------------------------------------------------------------

def guardar_resultado(res, ruta=RUTA_MODELO_NS):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(res, ruta)


def cargar_resultado(ruta=RUTA_MODELO_NS):
    ruta = Path(ruta)
    if not ruta.exists():
        return None
    try:
        return joblib.load(ruta)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# GRAFICOS (estilo oscuro coherente con la interfaz)
# ---------------------------------------------------------------------------

def _estilo(fig, axes):
    fig.patch.set_facecolor(C_TARJETA)
    for a in np.atleast_1d(axes):
        a.set_facecolor(C_FONDO)
        a.tick_params(colors=C_TEXTO)
        a.xaxis.label.set_color(C_TEXTO)
        a.yaxis.label.set_color(C_TEXTO)
        a.title.set_color(C_TEXTO)
        for s in a.spines.values():
            s.set_color("#27272A")
        a.grid(alpha=0.15)


def graficar_proyeccion(res, nombres_clases, colores_clases, punto_nuevo=None, mostrar_reales=True):
    """Mapa 2D (PCA) de las hojas: coloreado por grupo y, al lado, por clase real."""
    n_ax = 2 if mostrar_reales else 1
    fig, ax = plt.subplots(1, n_ax, figsize=(6.2 * n_ax, 5))
    ax = np.atleast_1d(ax)
    xy, g = res["coords2d"], res["etiquetas"]
    k = res["cfg"]["k"]
    for i in range(k):
        m = g == i
        ax[0].scatter(xy[m, 0], xy[m, 1], s=14, alpha=0.75, color=PALETA_GRUPOS[i % len(PALETA_GRUPOS)],
                      label=f"Grupo {i + 1}")
    cen = res["centroides2d"]
    ax[0].scatter(cen[:, 0], cen[:, 1], marker="X", s=150, color=C_TEXTO, edgecolor=C_FONDO, linewidth=1.2,
                  label="Centros")
    if punto_nuevo is not None:
        ax[0].scatter([punto_nuevo[0]], [punto_nuevo[1]], marker="*", s=420, color=C_ROJO,
                      edgecolor=C_TEXTO, linewidth=1.3, label="Hoja nueva", zorder=5)
    ax[0].set_title("Agrupación K-Means")
    ax[0].legend(facecolor=C_TARJETA, labelcolor=C_TEXTO, edgecolor="#27272A", fontsize=8, markerscale=1.2)

    if mostrar_reales:
        marcadores = ["o", "s", "^", "D"]
        for c, nombre in enumerate(nombres_clases):
            m = res["y_real"] == c
            ax[1].scatter(xy[m, 0], xy[m, 1], s=16, alpha=0.75, color=colores_clases[c], label=nombre,
                          marker=marcadores[c % len(marcadores)])
        ax[1].set_title("Clases reales (solo para comparar)")
        ax[1].legend(facecolor=C_TARJETA, labelcolor=C_TEXTO, edgecolor="#27272A", fontsize=8, markerscale=1.2)

    v = res["var_2d"]
    for a in ax:
        a.set_xlabel(f"Componente 1 ({v[0] * 100:.0f}% de la varianza)")
        a.set_ylabel(f"Componente 2 ({v[1] * 100:.0f}%)")
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def graficar_codo_silueta(ks, inercias, siluetas, k_sugerido=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, inercias, color=C_ROJO, marker="o")
    ax[0].set_title("Método del codo (inercia)")
    ax[0].set_ylabel("Inercia")
    ax[1].plot(ks, siluetas, color=C_VERDE, marker="s")
    ax[1].set_title("Silhouette")
    ax[1].set_ylabel("Silhouette")
    if k_sugerido is not None:
        ax[1].axvline(k_sugerido, color=C_TEXTO, linestyle="--", alpha=0.5)
    for a in ax:
        a.set_xlabel("Número de grupos (k)")
        a.set_xticks(ks)
    _estilo(fig, ax)
    fig.tight_layout()
    return fig


def graficar_contingencia(cont, nombres_clases):
    k = cont.shape[0]
    fig, ax = plt.subplots(figsize=(7.5, max(3.6, 0.6 * k + 1.8)))
    sns.heatmap(cont, annot=True, fmt="d", cmap=sns.blend_palette([C_TARJETA, C_ROJO], as_cmap=True), ax=ax, cbar=False,
                xticklabels=nombres_clases, yticklabels=[f"Grupo {i + 1}" for i in range(k)],
                annot_kws={"color": "white", "fontsize": 11}, linecolor=C_FONDO, linewidths=1)
    ax.set_xlabel("Clase real")
    ax.set_ylabel("Grupo K-Means")
    ax.set_title("Matriz de contingencia: Clústeres vs. Clases reales")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    _estilo(fig, ax)
    ax.grid(False)
    fig.tight_layout()
    return fig
