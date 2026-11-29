"""
app.py - Interfaz Streamlit
Diagnostico de enfermedades foliares en tomate (PlantVillage) con una CNN en PyTorch.

Ejecutar el Venv
.venv\Scripts\Activate.ps1

Ejecutar desde la raiz del proyecto:
    streamlit run app.py
"""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

from src import preprocesamiento as prep
from src import modelo_dl as dl
from src import modelo_ns as ns

st.set_page_config(page_title="Diagnóstico foliar - Tomate", layout="wide")

# ===========================================================================
# TEXTOS DE AYUDA (burbujas "?"). 
# ===========================================================================
AYUDA = {
    "secciones": "Dataset: revisa las imágenes y cómo se preparan. Aprendizaje profundo: entrena la red neuronal (CNN) y diagnostica hojas. Aprendizaje no supervisado: agrupa hojas parecidas sin usar etiquetas.",
    "resolucion": "Tamaño (en píxeles) al que se reduce cada imagen antes de entrar a la red.\n\n**128**: rápido, con menos detalle.\n\n**224**: más detalle (manchas pequeñas) pero unas 3 veces más lento.\n\nSin tarjeta gráfica (GPU), usa 128.",
    "max_por_clase": "Máximo de imágenes que se usan de cada clase.\n\n**Valor bajo (100)**: entrena rápido, pero el modelo ve pocos ejemplos y rinde peor.\n\n**Valor alto (2000)**: usa casi todo el dataset y rinde mejor, pero tarda mucho más.\n\n600 es un buen equilibrio en un computador sin GPU.",
    "epocas": "Una época = el modelo ve todas las imágenes de entrenamiento una vez.\n\n**Pocas (1-3)**: aprende poco (subajuste).\n\n**Muchas (20-30)**: aprende más, pero puede empezar a memorizar las fotos (sobreajuste) y tarda más.\n\nPunto de partida recomendado: 8 a 10.",
    "lr": "Learning rate (tasa de aprendizaje): qué tan grandes son los pasos con que el modelo corrige sus errores.\n\n**Muy bajo (0.0001)**: aprende lento pero seguro; necesita más épocas.\n\n**Muy alto (0.003)**: aprende rápido, pero puede 'pasarse' y volverse inestable.\n\n0.001 es un valor estándar con el optimizador Adam.",
    "batch": "Cuántas imágenes procesa el modelo antes de actualizar sus pesos.\n\n**Bajo (16)**: usa poca memoria; el aprendizaje es más 'ruidoso'.\n\n**Alto (64)**: aprendizaje más estable, pero usa más memoria RAM.\n\n32 es un valor equilibrado.",
    "dispositivo": "Procesador con el que se entrena. **cpu** = procesador común (más lento). **cuda** = tarjeta gráfica NVIDIA (mucho más rápida para redes neuronales).",
    "balance": "Cuántas veces más imágenes tiene la clase más grande que la más pequeña. 1.0 significa que todas tienen lo mismo. Si es mayor a 1.5 las clases están desbalanceadas; por eso se usa la división estratificada y las métricas 'macro'.",
    "distribucion": "Cantidad de imágenes que hay en el dataset por cada clase (estado de la hoja).",
    "division": "Las imágenes se separan en tres grupos:\n\n**Entrenamiento (70%)**: con estas imágenes el modelo aprende.\n\n**Validación (15%)**: sirve para vigilar el aprendizaje y elegir la mejor época.\n\n**Prueba (15%)**: imágenes que el modelo nunca vio; dan la nota final honesta.\n\nLa división es **estratificada**: cada grupo conserva la misma proporción de cada clase que el dataset completo. Así ningún grupo se queda sin ejemplos de una enfermedad y la evaluación es justa.",
    "preproceso": "Antes de entrar a la red, cada imagen se redimensiona al mismo tamaño y sus píxeles se pasan de 0-255 a 0-1 (normalización).\n\nAdemás, durante el **entrenamiento** se aplica *data augmentation*: se modifican al azar las imágenes (giros, rotación, cambios de brillo y contraste) para que el modelo vea más variedad y aprenda a reconocer la enfermedad en distintas posiciones y luces, en lugar de memorizar fotos. Nunca se aplica a validación ni a prueba.",
    "cnn": "CNN (Red Neuronal Convolucional): tipo de red neuronal especializada en imágenes. Sus capas 'convolucionales' detectan patrones visuales (bordes, manchas, texturas) y las capas siguientes los combinan para decidir la clase de la hoja.",
    "pytorch": "PyTorch: librería de Python que se usa para construir y entrenar redes neuronales.",
    "parametros": "Cantidad de números internos (pesos) que la red ajusta mientras aprende. Más parámetros = red más grande y más lenta.",
    "capas": "Cantidad de bloques convolucionales: cada uno detecta patrones más complejos que el anterior.",
    "perdida": "CrossEntropy (entropía cruzada): función que mide qué tan equivocadas son las predicciones. Castiga más cuando el modelo está muy seguro de una respuesta incorrecta. El entrenamiento intenta hacerla bajar.",
    "accuracy": "Porcentaje de hojas clasificadas correctamente sobre el total. Ejemplo: 0.95 = acertó 95 de cada 100. Puede engañar si las clases están desbalanceadas.",
    "precision": "De todas las hojas que el modelo marcó como una clase, cuántas realmente lo eran. Precision alta = pocas falsas alarmas.",
    "recall": "De todas las hojas que realmente eran de una clase, cuántas logró encontrar. Recall alto = casi no se le escapan casos enfermos.",
    "f1": "Promedio equilibrado entre Precision y Recall. Resume ambos en un solo número; solo es alto si los dos son buenos.",
    "macro": "Promedio macro: la métrica se calcula por separado para cada clase y luego se promedia, de modo que cada clase pesa igual aunque tenga menos imágenes.",
    "support": "Cantidad de imágenes reales de esa clase en el conjunto de prueba.",
    "curvas": "**Loss (pérdida)**: mide cuánto se equivoca el modelo; debe BAJAR con las épocas.\n\n**Accuracy**: porcentaje de aciertos; debe SUBIR.\n\nRojo = entrenamiento, verde = validación. Si el entrenamiento mejora pero la validación se estanca o empeora, hay sobreajuste.",
    "matriz": "Tabla que cruza lo REAL (filas) con lo PREDICHO (columnas).\n\nLa diagonal (celdas más oscuras) son los **aciertos**. Fuera de la diagonal están los **errores**: por ejemplo, la celda fila 'Tizón temprano' / columna 'Tizón tardío' cuenta hojas de tizón temprano que el modelo confundió con tizón tardío.",
    "sobreajuste": "Sobreajuste = el modelo memoriza las fotos de entrenamiento y falla con fotos nuevas. Se detecta comparando la accuracy de entrenamiento con la de validación en la mejor época: si la de entrenamiento es mucho mayor, hay sobreajuste.",
    "confianza": "Probabilidad que el modelo asigna a su respuesta. No es una garantía: un modelo puede estar muy seguro y equivocarse, sobre todo con imágenes distintas a las que vio al entrenar.",
    "ns": "**K-Means**: algoritmo que agrupa imágenes parecidas en 'clusters' sin usar las etiquetas.\n\n**PCA**: técnica que reduce muchas características a 2 o 3 para poder graficarlas.",

    # ---- Aprendizaje no supervisado ----
    "ns_etiquetas": "El agrupamiento NO usa las etiquetas (sana, tizón...) para formar los grupos. Las etiquetas reales solo se usan al final para comparar si los grupos que encontró coinciden con las clases conocidas.",
    "ns_max": "Cuántas fotos de cada clase se agrupan. Aunque el agrupamiento no usa las etiquetas, se toma la misma cantidad de cada clase para que el resultado no se incline hacia una.\n\n**Bajo (50)**: rápido, pero con pocas hojas los grupos son poco fiables.\n\n**Alto (1000)**: más fiable, la extracción de características tarda más.",
    "ns_img": "Tamaño al que se reduce la foto antes de extraer sus características.\n\n**64**: más rápido, menos detalle de textura.\n\n**128**: más detalle de bordes y manchas, algo más lento.",
    "ns_usar": "Qué información visual se usa para comparar hojas.\n\n**Color (HSV)**: los tonos de la hoja (verde sano, marrón o amarillo de las manchas).\n\n**Forma y textura (HOG)**: bordes y patrones (anillos, puntos).\n\n**Color y forma**: ambas, con el mismo peso.\n\nProbar cada opción muestra qué rasgos separan mejor las enfermedades.",
    "ns_var": "Varianza a conservar con PCA: cuánta de la información original se mantiene al reducir las características.\n\n**Baja (70%)**: pocas componentes; se elimina ruido pero se pierde detalle.\n\n**Alta (99%)**: casi todo; más componentes, más ruido y más lento.\n\n90% es un buen punto de partida.",
    "ns_k": "Número de grupos que K-Means va a formar. K-Means necesita que tú lo indiques.\n\n**k muy bajo**: se mezclan hojas distintas en un mismo grupo.\n\n**k muy alto**: un mismo tipo de hoja se parte en varios grupos.\n\nHay 4 clases reales, pero el agrupamiento no las conoce: prueba 3, 4, 5... y usa el análisis del codo y de la silueta como guía.",
    "ns_init": "K-Means empieza con centros al azar y el resultado depende de ese inicio. Con varios reinicios, se repite el proceso y se queda con la mejor agrupación.\n\n**Bajo (1)**: rápido, pero puede quedar en una mala agrupación.\n\n**Alto (20)**: más estable, algo más lento.\n\n10 es un valor estándar.",
    "hsv": "HSV describe el color con tres valores: Matiz (el color en sí: verde, amarillo, marrón...), Saturación (qué tan intenso o apagado) y Valor (brillo). Se usan histogramas: cuánta proporción de la hoja tiene cada tono.",
    "hog": "HOG (Histograma de Gradientes Orientados): describe la forma y textura contando hacia dónde apuntan los bordes en pequeñas zonas de la imagen. Sirve para captar manchas, anillos o puntos.",
    "pca": "PCA (Análisis de Componentes Principales): reduce cientos de características a pocas 'componentes' que conservan la mayor parte de la información. Permite agrupar mejor y dibujar las hojas en un mapa de 2 dimensiones: hojas parecidas quedan cerca.",
    "ns_codo": "Se prueban varios valores de k.\n\n**Inercia (codo)**: siempre baja al subir k; se busca el 'codo', donde deja de bajar tanto.\n\n**Silhouette**: mejor cuanto más alto.\n\nSon guías, no reglas: la decisión final es tuya.",
    "silueta": "Silhouette: mide qué tan bien separados están los grupos, sin usar etiquetas. Va de -1 a 1.\n\nCerca de 1: cada hoja se parece mucho a su grupo y poco a los demás.\n\nCerca de 0: los grupos están pegados o solapados.\n\nNegativo: hojas probablemente en el grupo equivocado.",
    "ari": "ARI (Adjusted Rand Index): compara los grupos con las clases reales.\n\n1 = coinciden perfecto.\n\nCerca de 0 = como agrupar al azar.\n\nPuede ser negativo. No importa en qué orden o con qué número se nombren los grupos.",
    "nmi": "NMI (información mutua normalizada): cuánta información sobre las clases reales aportan los grupos. Va de 0 a 1; 1 = los grupos explican perfectamente las clases.",
    "pureza": "Pureza: en cada grupo se toma la clase más frecuente; la pureza es el porcentaje de hojas que pertenecen a la clase mayoritaria de su grupo. Ojo: sube sola al aumentar k, así que no se debe usar sola.",
    "contingencia": "Tabla que cuenta cuántas hojas de cada clase real cayeron en cada grupo. Si cada fila (grupo) está dominada por una sola columna (clase), el agrupamiento coincide con las clases. Si los números se reparten parejo en una fila, ese grupo mezcla clases.",
    "n_componentes": "Cantidad de componentes PCA que se conservaron para agrupar (las que explican la varianza elegida).",
}

# ===========================================================================
# INFORMACION DE CADA CLASE (orientativa)
# ===========================================================================
COLOR_CLASE = {
    "Tomato_healthy": "#34D399",
    "Tomato_Early_blight": "#FBBF24",
    "Tomato_Late_blight": "#FB7185",
    "Tomato_Bacterial_spot": "#FDBA74",
}
INFO_CLASE = {
    "Tomato_healthy": {
        "causa": "No aplica.",
        "sintomas": "Color verde uniforme, sin manchas, halos ni deformaciones.",
        "recomendacion": "Mantener el monitoreo periódico, regar sin mojar el follaje y asegurar buena ventilación entre plantas.",
    },
    "Tomato_Early_blight": {
        "causa": "Hongo <i>Alternaria solani</i>.",
        "sintomas": "Manchas marrones con anillos concéntricos (como un blanco de tiro), a menudo con halo amarillo. Suelen aparecer primero en las hojas más viejas, las de abajo.",
        "recomendacion": "Retirar y eliminar las hojas afectadas, rotar cultivos, evitar mojar el follaje al regar y consultar a un técnico agrónomo sobre el tratamiento.",
    },
    "Tomato_Late_blight": {
        "causa": "Oomiceto <i>Phytophthora infestans</i> (organismo parecido a un hongo).",
        "sintomas": "Manchas grandes e irregulares, de aspecto aceitoso o empapado, que se oscurecen rápido. Con humedad puede verse un moho blanquecino por el envés. Avanza muy rápido con clima fresco y húmedo.",
        "recomendacion": "Actuar de inmediato: aislar o retirar plantas afectadas, mejorar la ventilación, reducir la humedad y consultar a un técnico agrónomo porque se propaga rápido.",
    },
    "Tomato_Bacterial_spot": {
        "causa": "Bacterias del género <i>Xanthomonas</i>.",
        "sintomas": "Manchas pequeñas, oscuras y de aspecto empapado en las hojas, a veces con halo amarillo. También pueden aparecer en los frutos con textura rugosa.",
        "recomendacion": "Usar semillas sanas, evitar el riego por aspersión sobre las hojas, no manipular plantas mojadas y consultar a un técnico agrónomo.",
    },
}

RUTA_RES = dl.RUTA_MODELO.parent / "resultados_cnn.json"
BANNER_PATH = Path(__file__).parent / "assets" / "banner_tomate.webp"

# ===========================================================================
# ESTILO
# ===========================================================================
st.markdown("""
<style>
html, body, [class*="css"] { font-family: "Segoe UI", system-ui, sans-serif; }
h1, h2, h3, h4 { font-family: "Segoe UI", system-ui, sans-serif !important; font-weight: 700 !important; }
code, pre, .mono { font-family: Consolas, "Courier New", monospace !important; }
.block-container { max-width: 1500px; padding-top: 2rem; padding-bottom: 3rem; }
p, li { line-height: 1.65; }
div[data-testid="stHeading"] h2 { border-bottom: 2px solid #34865B; padding-bottom: 8px; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #19251E 0%, #141D17 100%);
    border-right: 1px solid #2B3B30;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.8rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 7px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 8px 10px;
    border: 1px solid transparent;
    border-radius: 9px;
    transition: background-color 160ms ease, border-color 160ms ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #223329;
    border-color: #385441;
}

.hero {
    display: flex;
    align-items: center;
    gap: 20px;
    min-height: 190px;
    padding: 30px 34px;
    margin-bottom: 26px;
    overflow: hidden;
    background: linear-gradient(125deg, #1B2A20 0%, #17231C 58%, #22271C 100%);
    border: 1px solid #34483A;
    border-left: 5px solid #E76F51;
    border-radius: 16px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.18);
    background-position: center, right center;
    background-size: cover;
}
.hero-content { max-width: 900px; position: relative; z-index: 1; }
.hero-title { font-size: clamp(1.55rem, 2.5vw, 2.25rem); font-weight: 750; color: #F3F6F1; line-height: 1.18; }
.hero-title span { color: #F08A70; }
.hero-sub { color: #C0CCC2; margin: 8px 0 14px; font-size: 1rem; }
.badge {
    display: inline-block;
    padding: 5px 12px;
    margin: 0 6px 5px 0;
    border: 1px solid rgba(195, 216, 199, 0.2);
    border-radius: 999px;
    background: rgba(15, 25, 18, 0.78);
    color: #D0D9D1;
    font-size: 0.8rem;
    cursor: help;
}
.badge b { color: #72D09B; }
.side-logo { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.side-logo div { font-weight: 700; font-size: 1.05rem; color: #F3F6F1; line-height: 1.2; }
.side-logo small { color: #72D09B; font-weight: 600; font-size: 0.78rem; }

div[data-testid="stMetric"] {
    min-height: 105px;
    background: #1A261F;
    border: 1px solid #2E4034;
    border-left: 4px solid #55B77A;
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 5px 16px rgba(0, 0, 0, 0.12);
}
div[data-testid="stMetricLabel"] { color: #C0CCC2; }
div[data-testid="stMetricValue"] { color: #F3F6F1; font-weight: 650; }
.tarjeta {
    background: #1A261F;
    border: 1px solid #2E4034;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 5px 16px rgba(0, 0, 0, 0.1);
}
.tarjeta h4 { margin: 0 0 8px; color: #F3F6F1; }
.tarjeta p { margin: 5px 0; color: #D6DED7; font-size: 0.95rem; }
.tarjeta .nota { color: #AEBBB0; font-size: 0.82rem; margin-top: 12px; }
.barra-fondo { background: #2A382E; border-radius: 999px; height: 11px; width: 100%; }
.barra { height: 11px; border-radius: 999px; }
.fila-barra { display: flex; justify-content: space-between; gap: 10px; font-size: 0.92rem; margin: 12px 0 5px; color: #E8EEE9; }
.chip { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
.mono { color: #BAC7BC; }
.nombre-clase { font-weight: 650; margin-bottom: 6px; color: #E8EEE9; }

div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; }
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: #75D39C; }
div[data-testid="stExpander"] {
    border: 1px solid #304136;
    border-radius: 10px;
    background: rgba(26, 38, 31, 0.55);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border: 1px solid #304136;
    border-radius: 10px;
    overflow: hidden;
}
div[data-testid="stImage"] img { border-radius: 10px; }
div[data-testid="stFileUploader"] section {
    background: #1A261F;
    border-color: #49624F;
    border-radius: 12px;
}
button[kind="primary"] { font-weight: 650; }
div[data-testid="stCaptionContainer"] { color: #AEBBB0; }

@media (max-width: 700px) {
    .block-container { padding: 1.2rem 1rem 2rem; }
    .hero { min-height: 0; padding: 24px 20px; gap: 12px; }
    .hero > svg { width: 44px; height: 44px; flex: 0 0 44px; }
    .badge { padding: 4px 9px; font-size: 0.74rem; }
}
</style>
""", unsafe_allow_html=True)

LOGO_SVG = ("<svg width='{s}' height='{s}' viewBox='0 0 64 64' xmlns='http://www.w3.org/2000/svg'>"
            "<circle cx='32' cy='38' r='22' fill='#E11D48'/>"
            "<ellipse cx='24' cy='30' rx='6' ry='4' fill='#ffffff' opacity='0.18' transform='rotate(-30 24 30)'/>"
            "<path d='M32 19C27 19 22 16 19 12C25 11 29 14 32 17C35 14 39 11 45 12C42 16 37 19 32 19Z' fill='#10B981'/>"
            "<rect x='30' y='7' width='4' height='11' rx='2' fill='#059669'/></svg>")


# ===========================================================================
# FUNCIONES AUXILIARES
# ===========================================================================
def mostrar_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def barra_html(texto, pct, color, derecha=None):
    derecha = derecha if derecha is not None else f"{pct:.1f}%"
    return (f"<div class='fila-barra'><span><span class='chip' style='background:{color}'></span>{texto}</span>"
            f"<span class='mono'>{derecha}</span></div>"
            f"<div class='barra-fondo'><div class='barra' style='width:{min(pct, 100):.1f}%;background:{color}'></div></div>")


def guardar_resultados(res):
    RUTA_RES.parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_RES, "w", encoding="utf-8") as f:
        json.dump(res, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


def cargar_resultados():
    if not RUTA_RES.exists():
        return None
    try:
        with open(RUTA_RES, encoding="utf-8") as f:
            res = json.load(f)
        res["met"]["matriz"] = np.array(res["met"]["matriz"])
        return res
    except Exception:
        return None


# ===========================================================================
# ENCABEZADO
# ===========================================================================
banner_style = ""
if BANNER_PATH.is_file():
    banner_base64 = base64.b64encode(BANNER_PATH.read_bytes()).decode("ascii")
    banner_style = (
        "background-image: linear-gradient(90deg, rgba(17, 29, 21, .97) 0%, "
        "rgba(17, 29, 21, .88) 54%, rgba(17, 29, 21, .28) 100%), "
        f"url('data:image/webp;base64,{banner_base64}');"
    )

st.markdown(
    f"<div class='hero' style='{banner_style}'>" + LOGO_SVG.format(s=64) +
    "<div class='hero-content'><div class='hero-title'>Diagnóstico de <span>enfermedades foliares</span> en tomate</div>"
    "<div class='hero-sub'>Clasificación de hojas con visión por computadora</div>"
    "<span class='badge'><b>Área:</b> Visión por computadora</span>"
    f"<span class='badge' title='{AYUDA['cnn'].replace(chr(39), '')}'><b>Modelo:</b> CNN</span>"
    f"<span class='badge' title='{AYUDA['pytorch']}'><b>Librería:</b> PyTorch</span>"
    "<span class='badge' title='Imágenes de hojas de tomate etiquetadas por especialistas (Kaggle).'><b>Dataset:</b> PlantVillage</span>"
    "</div></div>", unsafe_allow_html=True)

# ===========================================================================
# BARRA LATERAL
# ===========================================================================
SEC_DATA = "Dataset y preprocesamiento"
SEC_DL = "Aprendizaje profundo (CNN)"
SEC_NS = "Aprendizaje no supervisado"

# Valores iniciales de los parametros. Se conservan aunque cambies de seccion.
PARAMS = {"p_img": 128, "p_max": 600, "p_ep": 8, "p_lr": 1e-3, "p_batch": 32,
          "ns_img": 128, "ns_max": 200, "ns_usar": "Color y forma", "ns_var": 90, "ns_k": 4, "ns_init": 10}
for _k, _v in PARAMS.items():
    st.session_state[_k] = st.session_state.get(_k, _v)

OPCIONES_USAR = ["Color (HSV)", "Forma y textura (HOG)", "Color y forma"]

with st.sidebar:
    st.markdown("<div class='side-logo'>" + LOGO_SVG.format(s=34) +
                "<div>Visión Foliar<br><small>Tomate</small></div></div>", unsafe_allow_html=True)
    seccion = st.radio("Módulos del proyecto", [SEC_DATA, SEC_DL, SEC_NS], help=AYUDA["secciones"])
    st.markdown("---")
    if seccion == SEC_DATA:
        with st.expander("Parámetros del dataset", expanded=True):
            st.selectbox("Resolución de entrada (px)", [128, 224], key="p_img", help=AYUDA["resolucion"])
            st.slider("Imágenes por clase (máximo)", 100, 2000, step=100, key="p_max", help=AYUDA["max_por_clase"])
            st.caption("Estos dos valores también los usa la CNN.")
    elif seccion == SEC_DL:
        with st.expander("Parámetros de la CNN", expanded=True):
            st.selectbox("Resolución de entrada (px)", [128, 224], key="p_img", help=AYUDA["resolucion"])
            st.slider("Imágenes por clase (máximo)", 100, 2000, step=100, key="p_max", help=AYUDA["max_por_clase"])
            st.slider("Épocas", 1, 30, key="p_ep", help=AYUDA["epocas"])
            st.select_slider("Learning rate", options=[1e-4, 3e-4, 1e-3, 3e-3], key="p_lr",
                             format_func=lambda v: f"{v:g}", help=AYUDA["lr"])
            st.select_slider("Batch size", options=[16, 32, 64], key="p_batch", help=AYUDA["batch"])
            st.caption(f"Dispositivo: **{dl.obtener_dispositivo()}**", help=AYUDA["dispositivo"])
    else:
        with st.expander("Parámetros del agrupamiento", expanded=True):
            st.slider("Imágenes por clase (máximo)", 50, 1000, step=50, key="ns_max", help=AYUDA["ns_max"])
            st.selectbox("Resolución de análisis (px)", [64, 128], key="ns_img", help=AYUDA["ns_img"])
            st.selectbox("Características a usar", OPCIONES_USAR, key="ns_usar", help=AYUDA["ns_usar"])
            st.slider("Varianza a conservar (PCA)", 70, 99, key="ns_var", format="%d%%", help=AYUDA["ns_var"])
            st.slider("Número de grupos (k)", 2, 10, key="ns_k", help=AYUDA["ns_k"])
            st.slider("Reinicios de K-Means", 1, 20, key="ns_init", help=AYUDA["ns_init"])

# Valores actuales (los usan las secciones de abajo)
img_size = st.session_state["p_img"]
max_por_clase = st.session_state["p_max"]
epocas = st.session_state["p_ep"]
lr = st.session_state["p_lr"]
batch = st.session_state["p_batch"]

hay_dataset = prep.dataset_disponible()

# ===========================================================================
# SECCION 1: DATASET Y PREPROCESAMIENTO
# ===========================================================================
if seccion == SEC_DATA:
    st.header("Dataset y preprocesamiento")
    st.caption("Explora las imágenes disponibles y cómo se preparan antes de entrar al modelo.")

    if not hay_dataset:
        st.error("No se encontró el dataset en `data/PlantVillage_Tomate/`.")
        st.code("python -m src.descargar_dataset", language="bash")
        st.stop()

    conteos = prep.conteo_por_clase()
    total = sum(conteos.values())
    desbalance = max(conteos.values()) / max(1, min(conteos.values()))
    c = st.columns(5)
    c[0].metric("Imágenes totales", f"{total:,}", help="Cantidad total de fotos de hojas de tomate disponibles en las 4 clases.")
    c[1].metric("Clases", len(prep.CLASES), help="Estados posibles de una hoja: sana y tres enfermedades.")
    c[2].metric("Clase más grande", f"{max(conteos.values()):,}", help="Cantidad de imágenes de la clase que más tiene.")
    c[3].metric("Clase más pequeña", f"{min(conteos.values()):,}", help="Cantidad de imágenes de la clase que menos tiene.")
    c[4].metric("Balance de clases", f"{desbalance:.2f}x", help=AYUDA["balance"])

    izq, der = st.columns(2)
    with izq:
        st.subheader("Distribución por clase", help=AYUDA["distribucion"])
        mayor = max(conteos.values())
        html = "".join(barra_html(prep.NOMBRES_LEGIBLES[k], 100 * v / mayor, COLOR_CLASE[k], f"{v:,}")
                       for k, v in conteos.items())
        st.markdown(html, unsafe_allow_html=True)
    with der:
        st.subheader("División de los datos", help=AYUDA["division"])
        rutas, etiquetas = prep.listar_imagenes(max_por_clase=max_por_clase)
        splits = prep.dividir_estratificado(rutas, etiquetas)
        filas = []
        for nombre, (r, y) in splits.items():
            fila = {"Conjunto": {"train": "Entrenamiento (70%)", "val": "Validación (15%)", "test": "Prueba (15%)"}[nombre],
                    "Total": len(r)}
            for i, k in enumerate(prep.CLASES):
                fila[prep.NOMBRES_LEGIBLES[k]] = int(np.sum(np.array(y) == i))
            filas.append(fila)
        st.dataframe(pd.DataFrame(filas), hide_index=True)
        st.caption(f"Se usan hasta {max_por_clase} imágenes por clase (se cambia en la barra lateral).")

    st.subheader("Cómo ve el modelo las imágenes", help=AYUDA["preproceso"])
    st.caption(f"Cada imagen se reduce a {img_size}×{img_size} px. Abajo, un ejemplo de las variaciones "
               "aleatorias que se aplican solo durante el entrenamiento.")
    st.button("Generar otras variaciones")
    cols = st.columns(4)
    for col, clase in zip(cols, prep.CLASES):
        archivo = sorted((prep.RUTA_DATASET / clase).glob("*"))[0]
        img = Image.open(archivo).convert("RGB")
        with col:
            st.markdown(f"<div class='nombre-clase'><span class='chip' style='background:{COLOR_CLASE[clase]}'></span>"
                        f"{prep.NOMBRES_LEGIBLES[clase]}</div>", unsafe_allow_html=True)
            st.image(img, width=200, caption="Original")
            st.image(prep.imagen_con_augmentation(img, img_size), width=200, caption="Variación de entrenamiento")

# ===========================================================================
# SECCION 2: APRENDIZAJE PROFUNDO
# ===========================================================================
elif seccion == SEC_DL:
    st.header("Aprendizaje profundo: CNN", help=AYUDA["cnn"])
    st.caption("Red neuronal convolucional (con PyTorch) que clasifica una hoja de tomate en 4 estados.",
               help=AYUDA["pytorch"])
    tab_entrena, tab_valida, tab_diag = st.tabs(["Entrenamiento", "Validación", "Diagnóstico de hoja"])

    # ------------------------------ ENTRENAMIENTO -------------------------
    with tab_entrena:
        modelo_tmp = dl.CNNFoliar(n_clases=len(prep.CLASES))
        k = st.columns(4)
        k[0].metric("Tipo de modelo", "CNN", help=AYUDA["cnn"])
        k[1].metric("Capas convolucionales", 4, help=AYUDA["capas"])
        k[2].metric("Parámetros", f"{dl.contar_parametros(modelo_tmp):,}", help=AYUDA["parametros"])
        k[3].metric("Clases de salida", len(prep.CLASES), help="Las 4 respuestas posibles: hoja sana, tizón temprano, tizón tardío o mancha bacteriana.")

        with st.expander("Ver estructura de la red"):
            st.markdown(
                "| Capa | Qué hace |\n|---|---|\n"
                "| Conv2D (×4: 32, 64, 128 y 128 filtros) | Detecta patrones visuales: primero bordes y colores, luego manchas y texturas |\n"
                "| BatchNorm | Estabiliza y acelera el aprendizaje |\n"
                "| ReLU | Deja pasar solo las señales positivas; permite aprender patrones complejos |\n"
                "| MaxPool | Reduce el tamaño de la imagen quedándose con lo más importante |\n"
                "| Flatten + Dense (256) | Combina todo lo detectado en una sola decisión |\n"
                "| Dropout (0.4) | Apaga neuronas al azar al entrenar para evitar que memorice |\n"
                "| Dense (4) + Softmax | Da una probabilidad para cada una de las 4 clases |\n")
            st.caption("Función de pérdida: CrossEntropy. Optimizador: Adam.", help=AYUDA["perdida"])

        st.caption(f"Configuración actual: {img_size} px · {epocas} épocas · learning rate {lr:g} · "
                   f"batch {batch} · hasta {max_por_clase} imágenes por clase (se cambia en la barra lateral)")

        if not hay_dataset:
            st.error("Primero descarga el dataset: `python -m src.descargar_dataset`")
        elif st.button("Entrenar CNN", type="primary"):
            with st.spinner("Preparando datos..."):
                loaders, splits = prep.crear_dataloaders(
                    img_size=img_size, batch_size=batch, max_por_clase=max_por_clase)
            barra = st.progress(0.0, text="Iniciando entrenamiento...")
            grafica = st.empty()

            def progreso(e, total, h):
                barra.progress(e / total, text=f"Época {e}/{total} | loss {h['loss'][-1]:.3f} | "
                                               f"accuracy validación {h['val_acc'][-1]:.3f}")
                fig = dl.graficar_curvas(h)
                grafica.pyplot(fig)
                plt.close(fig)

            modelo = dl.CNNFoliar(n_clases=len(prep.CLASES))
            hist = dl.entrenar(modelo, loaders, epocas=epocas, lr=lr, callback=progreso,
                               ruta_guardado=dl.RUTA_MODELO, clases=prep.CLASES, img_size=img_size)
            y_real, y_pred, _ = dl.evaluar(modelo, loaders["test"])
            res = {
                "hist": hist,
                "met": dl.calcular_metricas(y_real, y_pred, prep.CLASES),
                "n_test": int(len(y_real)),
                "cfg": f"{img_size} px · {epocas} épocas · lr {lr:g} · batch {batch} · {max_por_clase} imágenes/clase",
            }
            st.session_state["resultado"] = res
            guardar_resultados(res)
            st.cache_resource.clear()
            barra.empty()
            st.success(f"Entrenamiento terminado en {hist['tiempo_s']:.0f} s. Modelo guardado. "
                       "Revisa la pestaña Validación.")

    # ------------------------------ VALIDACION ----------------------------
    with tab_valida:
        res = st.session_state.get("resultado") or cargar_resultados()
        if not res:
            st.info("Aún no hay resultados. Entrena el modelo en la pestaña Entrenamiento.")
        else:
            st.session_state["resultado"] = res
            m, hist = res["met"], res["hist"]
            st.caption(f"Configuración usada: {res['cfg']}. Resultados sobre {res['n_test']} imágenes de prueba "
                       "que el modelo nunca vio.")
            k = st.columns(4)
            k[0].metric("Accuracy", f"{m['Accuracy']:.3f}", help=AYUDA["accuracy"])
            k[1].metric("Precision", f"{m['Precision']:.3f}", help=AYUDA["precision"])
            k[2].metric("Recall", f"{m['Recall']:.3f}", help=AYUDA["recall"])
            k[3].metric("F1-Score", f"{m['F1-Score']:.3f}", help=AYUDA["f1"])
            st.caption("Precision, Recall y F1 son promedio macro.", help=AYUDA["macro"])

            g1, g2 = st.columns([1.3, 1])
            with g1:
                st.subheader("Curvas de aprendizaje", help=AYUDA["curvas"])
                mostrar_fig(dl.graficar_curvas(hist))
            with g2:
                st.subheader("Matriz de confusión", help=AYUDA["matriz"])
                etiquetas = [prep.NOMBRES_LEGIBLES[c] for c in prep.CLASES]
                mostrar_fig(dl.graficar_matriz_confusion(m["matriz"], etiquetas))

            st.subheader("Reporte por clase")
            rep = pd.DataFrame(m["reporte"]).T.loc[prep.CLASES, ["precision", "recall", "f1-score", "support"]]
            rep.index = [prep.NOMBRES_LEGIBLES[c] for c in rep.index]
            rep.columns = ["Precision", "Recall", "F1-Score", "Support"]
            rep["Support"] = rep["Support"].astype(int)
            st.dataframe(rep.round(3), column_config={
                "Precision": st.column_config.NumberColumn("Precision", help=AYUDA["precision"]),
                "Recall": st.column_config.NumberColumn("Recall", help=AYUDA["recall"]),
                "F1-Score": st.column_config.NumberColumn("F1-Score", help=AYUDA["f1"]),
                "Support": st.column_config.NumberColumn("Support", help=AYUDA["support"]),
            })

            
    # ------------------------------ DIAGNOSTICO ---------------------------
    with tab_diag:
        @st.cache_resource
        def _cargar():
            return dl.cargar_modelo()

        cargado = _cargar()
        if cargado is None:
            st.warning("Todavía no hay un modelo entrenado. Entrénalo en la pestaña Entrenamiento.")
        else:
            modelo, clases, size_modelo = cargado
            izq, der = st.columns(2)
            with izq:
                st.subheader("Hoja a analizar")
                subida = st.file_uploader("Sube una foto de una hoja (JPG/PNG)", type=["jpg", "jpeg", "png"])
                muestras = sorted(p.name for p in (prep.RAIZ_PROYECTO / "muestras").glob("*")
                                  if p.suffix.lower() in prep.EXTENSIONES)
                elegida = st.selectbox("...o elige una muestra de prueba", ["(ninguna)"] + muestras)
                img = None
                if subida is not None:
                    img = Image.open(subida)
                elif elegida != "(ninguna)":
                    img = Image.open(prep.RAIZ_PROYECTO / "muestras" / elegida)
                    real = elegida.split("__")[0]
                    st.caption(f"Clase real (según el nombre del archivo): {prep.NOMBRES_LEGIBLES.get(real, real)}")
                if img is not None:
                    tensor, vista = prep.preprocesar_imagen(img, size_modelo)
                    a, b = st.columns(2)
                    a.image(img.convert("RGB"), width=220, caption="Original")
                    b.image(vista, width=220, caption=f"Lo que ve el modelo ({size_modelo}×{size_modelo})")

            with der:
                st.subheader("Diagnóstico")
                if img is None:
                    st.info("Sube una imagen o elige una muestra para ver el diagnóstico.")
                else:
                    probs = dl.predecir(modelo, tensor)
                    mejor = int(np.argmax(probs))
                    clase = clases[mejor]
                    color = COLOR_CLASE[clase]
                    estado = "HOJA SANA" if clase == "Tomato_healthy" else "ENFERMEDAD DETECTADA"
                    st.markdown(
                        f"<div class='tarjeta' style='border-left:6px solid {color}'>"
                        f"<span class='mono'>{estado}</span>"
                        f"<h2 style='margin:4px 0;color:{color}'>{prep.NOMBRES_LEGIBLES[clase]}</h2>"
                        f"<span class='mono'>Confianza: {probs[mejor] * 100:.1f}%</span></div>", unsafe_allow_html=True)
                    st.caption("Probabilidad por clase", help=AYUDA["confianza"])
                    orden = sorted(zip(clases, probs), key=lambda t: -t[1])
                    st.markdown("".join(barra_html(prep.NOMBRES_LEGIBLES[k], p * 100, COLOR_CLASE[k])
                                        for k, p in orden), unsafe_allow_html=True)
                    if probs[mejor] < 0.6:
                        st.warning("Confianza baja: la imagen puede no parecerse a las del entrenamiento "
                                   "(fondo distinto, otra planta o mala iluminación).")

            if img is not None:
                info = INFO_CLASE[clase]
                st.markdown(
                    f"<div class='tarjeta' style='border-left:6px solid {color}'>"
                    f"<h4>Sobre: {prep.NOMBRES_LEGIBLES[clase]}</h4>"
                    f"<p><b>Causa:</b> {info['causa']}</p>"
                    f"<p><b>Cómo se reconoce:</b> {info['sintomas']}</p>"
                    f"<p><b>Qué suele recomendarse:</b> {info['recomendacion']}</p>"
                    f"<p class='nota'>Información orientativa. El diagnóstico definitivo debe confirmarlo un especialista.</p></div>",
                    unsafe_allow_html=True)

# ===========================================================================
# SECCION 3: APRENDIZAJE NO SUPERVISADO
# ===========================================================================
else:
    st.header("Aprendizaje no supervisado: Agrupamiento (Clustering)", help=AYUDA["ns"])
    st.caption("Realiza el ajuste (fitting) del modelo K-Means para agrupar las hojas por parecido visual (color y forma) "
           "sin usar las etiquetas. Las etiquetas reales solo se usan al final, para validar.", help=AYUDA["ns_etiquetas"])

    USAR_MAP = {"Color (HSV)": "color", "Forma y textura (HOG)": "forma", "Color y forma": "ambas"}
    USAR_INV = {v: k for k, v in USAR_MAP.items()}
    ns_max = st.session_state["ns_max"]
    ns_img = st.session_state["ns_img"]
    usar_txt = st.session_state["ns_usar"]
    usar = USAR_MAP[usar_txt]
    ns_var = st.session_state["ns_var"] / 100
    ns_k = st.session_state["ns_k"]
    ns_init = st.session_state["ns_init"]
    nombres = [prep.NOMBRES_LEGIBLES[c] for c in prep.CLASES]
    colores = [COLOR_CLASE[c] for c in prep.CLASES]

    def obtener_caracteristicas(tam, max_clase):
        """Extrae color y HOG una sola vez y reutiliza el resultado mientras no cambien tam ni max_clase."""
        clave = (tam, max_clase)
        c = st.session_state.get("ns_feats")
        if c and c["clave"] == clave:
            return c
        rutas, y = prep.listar_imagenes(max_por_clase=max_clase)
        barra = st.progress(0.0, text="Extrayendo características de las imágenes...")

        def prog(i, n):
            barra.progress(i / n, text=f"Extrayendo características: {i}/{n} imágenes")

        Xc, Xh = ns.extraer_lote(rutas, tam, callback=prog)
        barra.empty()
        c = {"clave": clave, "Xc": Xc, "Xh": Xh, "y": y, "rutas": rutas}
        st.session_state["ns_feats"] = c
        return c

    res = st.session_state.get("ns_res") or ns.cargar_resultado()
    tab_a, tab_r, tab_e, tab_n = st.tabs(["Agrupamiento", "Resultados", "Ejemplos por grupo", "Asignar una hoja"])

    # ------------------------------ AGRUPAMIENTO --------------------------
    with tab_a:
        pasos = [("1", "Extraer", "Color (HSV) y forma (HOG) de cada foto."),
                 ("2", "Reducir", "Estandarizar y aplicar PCA para quedarse con lo esencial."),
                 ("3", "Ajustar y Agrupar", "Ajuste (fitting) de K-Means para formar k grupos (clustering)."),
                 ("4", "Evaluar", "Silhouette y comparación con las clases reales.")]
        for col, (n, t, d) in zip(st.columns(4), pasos):
            col.markdown(f"<div class='tarjeta'><h4><span style='color:#10B981'>{n}.</span> {t}</h4><p>{d}</p></div>",
                         unsafe_allow_html=True)
        st.caption("Qué es HSV y HOG", help=AYUDA["hsv"] + "\n\n" + AYUDA["hog"])
        st.caption(f"Configuración actual: hasta {ns_max} imágenes por clase · {ns_img} px · {usar_txt} · "
                   f"varianza {ns_var * 100:.0f}% · k = {ns_k} · {ns_init} reinicios "
                   "(se cambia en la barra lateral)")

        if not hay_dataset:
            st.error("Primero descarga el dataset: `python -m src.descargar_dataset`")
        else:
            b1, b2 = st.columns(2)
            analizar = b1.button("Analizar cuántos grupos (k)")
            agrupar = b2.button("Agrupar imágenes", type="primary")

            if analizar:
                c = obtener_caracteristicas(ns_img, ns_max)
                with st.spinner("Probando distintos valores de k..."):
                    ks, ine, sil, ksug = ns.analizar_k(c["Xc"], c["Xh"], usar, ns_var, 2, 8, 5)
                st.session_state["ns_kan"] = {
                    "ks": ks, "ine": ine, "sil": sil, "ksug": ksug,
                    "cfg": f"{usar_txt} · varianza {ns_var * 100:.0f}% · {len(c['y'])} imágenes"}

            if agrupar:
                c = obtener_caracteristicas(ns_img, ns_max)
                with st.spinner("Agrupando..."):
                    res = ns.agrupar(c["Xc"], c["Xh"], c["y"], c["rutas"], ns_k, usar, ns_var, ns_init, ns_img)
                st.session_state["ns_res"] = res
                st.success("Agrupamiento terminado. Revisa las pestañas Resultados y Ejemplos por grupo.")

            kan = st.session_state.get("ns_kan")
            if kan:
                st.subheader("¿Cuántos grupos conviene usar?", help=AYUDA["ns_codo"])
                st.caption(f"Análisis hecho con: {kan['cfg']}")
                mostrar_fig(ns.graficar_codo_silueta(kan["ks"], kan["ine"], kan["sil"], kan["ksug"]))
                st.markdown(f"La mayor Silhouette aparece con **k = {kan['ksug']}**. Es solo una guía: "
                            "mira también el codo y qué tan interpretables son los grupos.")

    # ------------------------------ RESULTADOS ----------------------------
    with tab_r:
        if not res:
            st.info("Aún no hay resultados. Agrupa las imágenes en la pestaña Agrupamiento.")
        else:
            st.session_state["ns_res"] = res
            cfg, m = res["cfg"], res["metricas"]
            st.caption(f"Configuración usada: {cfg['n_imagenes']} imágenes · {USAR_INV[cfg['usar']]} · "
                       f"k = {cfg['k']} · varianza {cfg['varianza'] * 100:.0f}% · {cfg['n_init']} reinicios · "
                       f"{cfg['img_size']} px")
            k = st.columns(4)
            k[0].metric("Silhouette", f"{m['silueta']:.3f}", help=AYUDA["silueta"])
            k[1].metric("ARI", f"{m['ari']:.3f}", help=AYUDA["ari"])
            k[2].metric("NMI", f"{m['nmi']:.3f}", help=AYUDA["nmi"])
            k[3].metric("Pureza", f"{m['pureza']:.3f}", help=AYUDA["pureza"])
            st.caption("Silhouette no usa etiquetas. ARI, NMI y Pureza comparan los grupos con las clases reales.",
                       help=AYUDA["ns_etiquetas"])
            k2 = st.columns(3)
            k2[0].metric("Características por hoja", f"{m['n_caracteristicas']:,}",
                         help="Cantidad de números que describen cada foto antes de reducirlos con PCA.")
            k2[1].metric("Componentes PCA", m["n_componentes"], help=AYUDA["n_componentes"])
            k2[2].metric("Varianza conservada", f"{m['varianza_conservada'] * 100:.1f}%", help=AYUDA["ns_var"])

            st.subheader("Mapa de las hojas (PCA en 2D)", help=AYUDA["pca"])
            mostrar_fig(ns.graficar_proyeccion(res, nombres, colores))
            st.caption("Cada punto es una hoja. Los colores de los grupos no tienen relación con los colores de las clases.")

            st.subheader("Matriz de contingencia (Grupos K-Means vs. Clases reales)", help=AYUDA["contingencia"])
            mostrar_fig(ns.graficar_contingencia(res["contingencia"], nombres))
            st.caption("Cada fila muestra cómo se repartieron las hojas reales dentro de cada grupo formado sin etiquetas.")
            
            
            with st.expander("Lectura de resultados"):
                st.markdown(
                    "- **Silhouette** alto: los grupos están bien separados entre sí. No depende de las etiquetas.\n"
                    "- **ARI y NMI** altos: los grupos coinciden con las clases reales. Valores bajos no significan "
                    "que el agrupamiento esté mal: puede estar agrupando por otro criterio (por ejemplo, por color de fondo o "
                    "iluminación en vez de por enfermedad).\n"
                    "- **Tabla de contingencia**: mira si cada grupo está dominado por una sola clase y qué clases se mezclan.\n"
                    "- Prueba cambiar las *características a usar* (solo color, solo forma, ambas) para ver qué rasgo separa mejor.")

    # ------------------------------ EJEMPLOS POR GRUPO --------------------
    with tab_e:
        if not res:
            st.info("Aún no hay resultados. Agrupa las imágenes en la pestaña Agrupamiento.")
        else:
            kk = res["cfg"]["k"]
            tam = res["contingencia"].sum(axis=1)
            g = st.selectbox("Grupo", list(range(kk)), format_func=lambda i: f"Grupo {i + 1} ({int(tam[i])} hojas)",
                             key="ns_grupo_sel")
            comp = ns.composicion_grupo(res, g)
            st.subheader("¿De qué clases son las hojas de este grupo?", help=AYUDA["contingencia"])
            orden = np.argsort(-comp)
            st.markdown("".join(barra_html(nombres[c], comp[c] * 100, colores[c]) for c in orden),
                        unsafe_allow_html=True)
            st.subheader("Hojas más representativas")
            st.caption("Son las más cercanas al centro del grupo: muestran qué tienen en común.")
            cols = st.columns(4)
            for j, i in enumerate(res["representantes"][g][:8]):
                ruta = prep.RAIZ_PROYECTO / res["rutas"][i]
                if ruta.exists():
                    cols[j % 4].image(Image.open(ruta).convert("RGB"), width=170,
                                      caption=f"Real: {nombres[int(res['y_real'][i])]}")

    # ------------------------------ ASIGNAR UNA HOJA ----------------------
    with tab_n:
        if not res:
            st.info("Aún no hay resultados. Agrupa las imágenes en la pestaña Agrupamiento.")
        else:
            izq, der = st.columns(2)
            with izq:
                st.subheader("Hoja a analizar")
                subida = st.file_uploader("Sube una foto de una hoja (JPG/PNG)", type=["jpg", "jpeg", "png"],
                                          key="ns_subida")
                muestras = sorted(p.name for p in (prep.RAIZ_PROYECTO / "muestras").glob("*")
                                  if p.suffix.lower() in prep.EXTENSIONES)
                elegida = st.selectbox("...o elige una muestra de prueba", ["(ninguna)"] + muestras, key="ns_muestra")
                img = None
                if subida is not None:
                    img = Image.open(subida)
                elif elegida != "(ninguna)":
                    img = Image.open(prep.RAIZ_PROYECTO / "muestras" / elegida)
                if img is not None:
                    st.image(img.convert("RGB"), width=220, caption="Hoja a asignar")
            with der:
                st.subheader("Grupo asignado")
                if img is None:
                    st.info("Sube una imagen o elige una muestra.")
                else:
                    a = ns.asignar_imagen(res, img)
                    g = a["grupo"]
                    comp = ns.composicion_grupo(res, g)
                    mayor = int(np.argmax(comp))
                    color_g = ns.PALETA_GRUPOS[g % len(ns.PALETA_GRUPOS)]
                    st.markdown(
                        f"<div class='tarjeta' style='border-left:6px solid {color_g}'>"
                        f"<span class='mono'>GRUPO ASIGNADO</span>"
                        f"<h2 style='margin:4px 0;color:{color_g}'>Grupo {g + 1}</h2>"
                        f"<span class='mono'>Este grupo está formado sobre todo por: {nombres[mayor]} "
                        f"({comp[mayor] * 100:.0f}%)</span></div>", unsafe_allow_html=True)
                    st.caption(f"Esta hoja está más lejos del centro del grupo que el {a['percentil']:.0f}% de las hojas "
                               "de ese grupo.")
                    if a["percentil"] > 95:
                        st.warning("La hoja queda lejos del centro de su grupo: se parece poco a las hojas conocidas "
                                   "(fondo distinto, otra planta o mala iluminación).")
                    st.caption("Esto no es un diagnóstico: el agrupamiento no conoce las enfermedades, solo indica a qué "
                               "hojas se parece. Para diagnosticar usa la sección de la CNN.")
            if img is not None:
                mostrar_fig(ns.graficar_proyeccion(res, nombres, colores, punto_nuevo=a["z2d"], mostrar_reales=False))
