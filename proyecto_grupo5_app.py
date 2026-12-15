# =============================================================================
# Proyecto Final ADM-3083 · Grupo 5 · Caso C: Marketing y segmentación
# Pregunta principal: ¿Cómo es el cliente de alto valor y por qué canal conviene llegarle?
# Integrantes: Casias Vélez, Gavilanes Ramírez, Olivo
# Ejecutar con:  streamlit run proyecto_grupo5_app.py
# =============================================================================
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Cliente de alto valor · Grupo 5", page_icon="🍷", layout="wide")

# -----------------------------------------------------------------------------
# Paleta propia (pensada para fondo blanco)
#   Vino = color de énfasis (lo que queremos que la gerencia mire)
#   Gris = contexto / el resto
# -----------------------------------------------------------------------------
VINO = "#7B1E3A"
TEAL = "#1F6F78"
ORO = "#A67C00"
GRIS = "#BDBDBD"
GRIS_OSC = "#5F5F5F"
PALETA = [VINO, TEAL, ORO, GRIS_OSC]
ESCALA = ["#F7ECEF", "#E3B7C4", "#C27A92", "#9B3E5F", "#7B1E3A"]  # secuencial (claro → vino)
COLOR_CANAL = {"Tienda": VINO, "Web": TEAL, "Catálogo": ORO}

ORDEN_EDUC = ["Básica", "Segundo ciclo", "Grado", "Maestría", "Doctorado"]
ORDEN_CIVIL = ["Casado/a", "Unión libre", "Soltero/a", "Divorciado/a", "Viudo/a"]
ORDEN_HOGAR = ["Sin hijos", "Solo adolescentes", "Con niños"]
ORDEN_SEG = ["Bajo", "Medio-bajo", "Medio-alto", "Alto"]
CAMPANAS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
GASTOS = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]


# -----------------------------------------------------------------------------
# Formatos de números
# -----------------------------------------------------------------------------
def pct(x, dec=1):
    return "–" if pd.isna(x) else f"{x * 100:.{dec}f}%"


def usd(x):
    return "–" if pd.isna(x) else f"${x:,.0f}"


def md(texto):
    """st.markdown escapando '$' (si no, Streamlit lo toma como fórmula LaTeX y se 'come' las cifras)."""
    st.markdown(texto.replace("$", "\\$"))


def info(texto):
    st.info(texto.replace("$", "\\$"))


def veces(a, b):
    return np.nan if (pd.isna(a) or pd.isna(b) or b == 0) else a / b


# -----------------------------------------------------------------------------
# Carga, limpieza y variables calculadas
# -----------------------------------------------------------------------------
@st.cache_data
def cargar_datos():
    df = pd.read_csv("marketing_campaign.csv", encoding="utf-8-sig")
    n_original = len(df)
    limpieza = []

    # Columnas constantes (mismo valor en todas las filas): no aportan información
    df = df.drop(columns=["Z_CostContact", "Z_Revenue"])

    m = df["Income"].isna()
    limpieza.append(("Clientes sin ingreso registrado", int(m.sum()), "Se eliminan: el ingreso es clave para segmentar."))
    df = df[~m]

    m = df["Year_Birth"] < 1940
    limpieza.append(("Año de nacimiento imposible (1893, 1899, 1900)", int(m.sum()), "Se eliminan: tendrían más de 110 años."))
    df = df[~m]

    m = df["Income"] > 200_000
    limpieza.append(("Ingreso atípico de $666,666", int(m.sum()), "Se elimina: es 4 veces el siguiente ingreso más alto."))
    df = df[~m]

    m = df["Marital_Status"].isin(["Absurd", "YOLO"])
    limpieza.append(("Estado civil sin sentido ('Absurd', 'YOLO')", int(m.sum()), "Se eliminan. 'Alone' se agrupa con 'Soltero/a'."))
    df = df[~m].copy()

    # Traducción de categorías al español
    df["Educación"] = df["Education"].map(
        {"Basic": "Básica", "2n Cycle": "Segundo ciclo", "Graduation": "Grado", "Master": "Maestría", "PhD": "Doctorado"}
    )
    df["Estado civil"] = df["Marital_Status"].map(
        {"Married": "Casado/a", "Together": "Unión libre", "Single": "Soltero/a", "Alone": "Soltero/a",
         "Divorced": "Divorciado/a", "Widow": "Viudo/a"}
    )

    # ---------------- Variables calculadas ----------------
    # Edad al 2014 (último año de registro de clientes en el dataset)
    df["Edad"] = 2014 - df["Year_Birth"]
    # Hijos y tipo de hogar
    df["Hijos"] = df["Kidhome"] + df["Teenhome"]
    df["Tipo de hogar"] = np.select(
        [df["Kidhome"] > 0, df["Teenhome"] > 0], ["Con niños", "Solo adolescentes"], default="Sin hijos"
    )
    # Gasto en productos de alto valor = vinos + productos exclusivos (últimos 2 años)
    df["Gasto alto valor"] = df["MntWines"] + df["MntGoldProds"]
    df["Gasto total"] = df[GASTOS].sum(axis=1)
    # Compras por canal
    df["Compras totales"] = df["NumWebPurchases"] + df["NumStorePurchases"] + df["NumCatalogPurchases"]
    df["% compras web"] = np.where(df["Compras totales"] > 0, df["NumWebPurchases"] / df["Compras totales"], np.nan)
    # Nº de campañas anteriores (1 a 5) que aceptó
    df["Campañas previas aceptadas"] = df[CAMPANAS].sum(axis=1)

    # Cliente de alto valor = 25% de clientes que más gasta en vinos + exclusivos
    umbral_av = df["Gasto alto valor"].quantile(0.75)
    df["Segmento valor"] = np.where(df["Gasto alto valor"] >= umbral_av, "Alto valor", "Resto")

    # Segmento de ingreso por cuartiles: "ingreso alto" = 25% de mayores ingresos
    cortes = df["Income"].quantile([0.25, 0.50, 0.75]).tolist()
    df["Segmento ingreso"] = pd.cut(
        df["Income"], bins=[-np.inf] + cortes + [np.inf], labels=ORDEN_SEG
    )

    # Grupos de recencia (días desde la última compra)
    df["Recencia"] = pd.cut(
        df["Recency"], bins=[-1, 19, 39, 59, 79, 99], labels=["0-19", "20-39", "40-59", "60-79", "80-99"]
    )
    return df, n_original, limpieza, umbral_av, cortes


df, N_ORIGINAL, LIMPIEZA, UMBRAL_AV, CORTES = cargar_datos()
CORTE_ALTO = CORTES[2]


# -----------------------------------------------------------------------------
# Estilo común de los gráficos: sin cuadrículas, sin bordes, fondo blanco
# -----------------------------------------------------------------------------
def estilo(fig, titulo, subtitulo="", alto=430, leyenda=False, ancho_txt=40):
    # Los títulos largos se parten en varias líneas para que no se corten en pantallas angostas
    lineas_t = textwrap.wrap(titulo, ancho_txt)
    lineas_s = textwrap.wrap(subtitulo, int(ancho_txt * 1.25)) if subtitulo else []
    texto = "<br>".join(f"<b>{l}</b>" for l in lineas_t)
    if lineas_s:
        texto += "<br>" + "<br>".join(f"<span style='font-size:12px;color:#666'>{l}</span>" for l in lineas_s)
    arriba = 44 + 22 * len(lineas_t) + 17 * len(lineas_s)  # 14 px extra: aire arriba para que la 1.ª línea no se corte
    fig.update_layout(
        title=dict(text=texto, x=0, xanchor="left", y=1, yanchor="top", pad=dict(t=14), font=dict(size=16, color="#222")),
        template="plotly_white", plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Arial", size=13, color="#333"), colorway=PALETA,
        height=alto + arriba - 80, margin=dict(l=10, r=20, t=arriba, b=70 if leyenda else 10),
        showlegend=leyenda,
        legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, title=None),
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    return fig


def linea_promedio(fig, y, etiqueta):
    """Línea de referencia horizontal con su etiqueta afuera, a la derecha (no tapa barras)."""
    fig.add_hline(y=y, line_dash="dot", line_color=GRIS_OSC)
    fig.add_annotation(xref="paper", x=1.01, xanchor="left", y=y, yanchor="middle", text=etiqueta,
                       showarrow=False, font=dict(color=GRIS_OSC, size=12))
    fig.update_layout(margin_r=95)


def mostrar(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, theme=None)


# -----------------------------------------------------------------------------
# Barra lateral: filtros globales (afectan TODA la app)
# -----------------------------------------------------------------------------
st.sidebar.title("🍷 Filtros")
st.sidebar.caption("Estos filtros cambian todas las métricas, gráficos y textos de las pestañas.")

educ_sel = st.sidebar.multiselect("Nivel de educación", ORDEN_EDUC, default=ORDEN_EDUC)
civil_sel = st.sidebar.multiselect("Estado civil", ORDEN_CIVIL, default=ORDEN_CIVIL)

ing_min, ing_max = int(df["Income"].min() // 1000 * 1000), int(np.ceil(df["Income"].max() / 1000) * 1000)
rango_ing = st.sidebar.slider("Ingreso anual del hogar (USD)", ing_min, ing_max, (ing_min, ing_max), step=1000, format="$%d")

hogar_sel = st.sidebar.selectbox("Tipo de hogar", ["Todos los hogares"] + ORDEN_HOGAR)

edad_min, edad_max = int(df["Edad"].min()), int(df["Edad"].max())
rango_edad = st.sidebar.slider("Edad del cliente", edad_min, edad_max, (edad_min, edad_max))

f = df[
    df["Educación"].isin(educ_sel)
    & df["Estado civil"].isin(civil_sel)
    & df["Income"].between(*rango_ing)
    & df["Edad"].between(*rango_edad)
]
if hogar_sel != "Todos los hogares":
    f = f[f["Tipo de hogar"] == hogar_sel]

# Descarga de la lista filtrada de clientes de alto valor (para que marketing sepa a quién llegarle)
av_descarga = f[f["Segmento valor"] == "Alto valor"]
st.sidebar.download_button(
    "⬇️ Descargar clientes de alto valor (CSV)",
    data=av_descarga.to_csv(index=False).encode("utf-8-sig"),
    file_name="clientes_alto_valor.csv",
    mime="text/csv",
    disabled=av_descarga.empty,
    help=f"{len(av_descarga):,} clientes de alto valor con los filtros actuales.",
)

st.sidebar.markdown("---")
with st.sidebar.expander("📚 Fuentes y uso de IA"):
    md(
        """
**Dataset**
Rodsaldanha. (s.f.). *Marketing campaign* [Conjunto de datos]. Kaggle.
https://www.kaggle.com/datasets/rodsaldanha/arketing-campaign

**Inteligencia artificial**
Anthropic. (2026). *Claude* (versión Sonnet 5.5) [Modelo de lenguaje grande]. https://claude.ai

Usamos la IA para escribir el código en Python (pandas, Plotly y Streamlit).
El grupo revisó que cada gráfico muestre lo que dice su título y que las cifras coincidan con los datos.
"""
    )

# -----------------------------------------------------------------------------
# Encabezado
# -----------------------------------------------------------------------------
st.title("¿Cómo es el cliente de alto valor y por qué canal conviene llegarle?")
md(
    "Dashboard para la **Gerencia de Marketing** · Grupo 5 · "
    "Use los filtros de la izquierda para elegir un grupo de clientes; cada pestaña responde una pregunta."
)

if f.empty:
    st.warning("No hay clientes con esta combinación de filtros. Amplíe el rango de ingreso o de edad, o elija más niveles de educación o estados civiles.")
    st.stop()

with st.expander("ℹ️ Sobre los datos: limpieza y variables calculadas"):
    c1, c2 = st.columns(2)
    with c1:
        md(f"**Limpieza.** El archivo original tiene **{N_ORIGINAL:,} clientes**. Quedan **{len(df):,}** después de:")
        st.dataframe(
            pd.DataFrame(LIMPIEZA, columns=["Problema", "Clientes", "Qué hicimos"]),
            hide_index=True,
        )
        md("También eliminamos `Z_CostContact` y `Z_Revenue`, que tienen el mismo valor en todas las filas.")
    with c2:
        md(
            f"""
**Variables calculadas en la app**
- **Gasto alto valor** = `MntWines + MntGoldProds`: gasto en vinos y productos exclusivos en los últimos 2 años.
- **Gasto total** = suma de los 6 rubros de gasto (`MntWines` a `MntGoldProds`) en los últimos 2 años.
- **Cliente de alto valor**: el 25% de clientes con mayor gasto alto valor (≥ **{usd(UMBRAL_AV)}**).
- **Segmento de ingreso**: cuartiles del ingreso. *Ingreso alto* = desde **{usd(CORTE_ALTO)}** al año (25% superior).
- **% compras web** = `NumWebPurchases / (web + tienda + catálogo)`.
- **Tipo de hogar**: sin hijos, solo adolescentes (`Teenhome > 0`) o con niños (`Kidhome > 0`).
- **Edad** = 2014 − `Year_Birth` (2014 es el último año de registro de clientes).
- **Campañas previas aceptadas** = suma de `AcceptedCmp1` a `AcceptedCmp5`.
"""
        )

# -----------------------------------------------------------------------------
# Métricas principales (comparadas con la base completa)
# -----------------------------------------------------------------------------
def kpis(d):
    return {
        "n": len(d),
        "av": (d["Segmento valor"] == "Alto valor").mean(),
        "gasto": d["Gasto alto valor"].mean(),
        "gasto_total": d["Gasto total"].mean(),
        "resp": d["Response"].mean(),
        "web": d["NumWebPurchases"].sum() / d["Compras totales"].sum(),
    }


k, kb = kpis(f), kpis(df)


def delta_pp(a, b):
    """Diferencia en puntos porcentuales vs. la base; None si no hay diferencia (sin flecha)."""
    d = (a - b) * 100
    return None if abs(d) < 0.05 else f"{d:+.1f} pp vs. base"


def delta_rel(a, b):
    d = veces(a, b) - 1
    return None if abs(d) < 0.005 else f"{d:+.0%} vs. base"


# 2 filas de 3 para que los nombres de las métricas se lean completos
m1, m2, m3 = st.columns(3)
m4, m5, m6 = st.columns(3)
m1.metric("Clientes en el filtro", f"{k['n']:,}", f"{k['n'] / kb['n']:.0%} de la base", delta_color="off")
m2.metric("Clientes de alto valor", pct(k["av"]), delta_pp(k["av"], kb["av"]))
m3.metric("Gasto promedio por cliente", usd(k["gasto_total"]), delta_rel(k["gasto_total"], kb["gasto_total"]),
          help="Gasto total en los 6 rubros de productos, últimos 2 años.")
m4.metric("Gasto en vinos + exclusivos", usd(k["gasto"]), delta_rel(k["gasto"], kb["gasto"]))
m5.metric("Respuesta última campaña", pct(k["resp"]), delta_pp(k["resp"], kb["resp"]))
m6.metric("Compras hechas por web", pct(k["web"]), delta_pp(k["web"], kb["web"]))

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 · ¿Quién es el cliente de alto valor?",
    "2 · ¿Por qué canal llegarle?",
    "3 · ¿Quién respondió a la campaña?",
    "4 · Pregunta propia: ¿cuándo contactarlo?",
    "✅ Conclusiones y recomendaciones",
])

# =============================================================================
# PESTAÑA 1 · Perfil del cliente de alto valor
# =============================================================================
with tab1:
    md(
        "**Qué muestra:** cuánto gastan en vinos y productos exclusivos los distintos tipos de cliente, "
        "y en qué se diferencia el cliente de alto valor del resto. "
        "**Cómo leerla:** el color vino marca el grupo que más gasta; el gris es el resto."
    )
    # Filtro propio de esta pestaña (solo cambia los gráficos de esta pestaña)
    opcion = st.radio(
        "Gasto a analizar (solo esta pestaña):",
        ["Vinos + exclusivos", "Solo vinos", "Solo exclusivos"], horizontal=True,
    )
    col_gasto = {"Vinos + exclusivos": "Gasto alto valor", "Solo vinos": "MntWines", "Solo exclusivos": "MntGoldProds"}[opcion]
    nombre_gasto = opcion.lower()

    c1, c2 = st.columns(2)

    # --- Barras: gasto promedio por tipo de hogar ---
    with c1:
        g = f.groupby("Tipo de hogar")[col_gasto].mean().reindex(ORDEN_HOGAR).dropna().reset_index()
        top = g.loc[g[col_gasto].idxmax()]
        colores = [VINO if h == top["Tipo de hogar"] else GRIS for h in g["Tipo de hogar"]]
        fig = go.Figure(go.Bar(
            x=g[col_gasto], y=g["Tipo de hogar"], orientation="h", marker_color=colores,
            text=[usd(v) for v in g[col_gasto]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:$,.0f}<extra></extra>",
        ))
        if len(g) > 1:
            bajo = g.loc[g[col_gasto].idxmin()]
            titulo = f"Hogares '{top['Tipo de hogar'].lower()}' gastan {veces(top[col_gasto], bajo[col_gasto]):.1f}x más que '{bajo['Tipo de hogar'].lower()}'"
        else:
            titulo = f"Hogares '{top['Tipo de hogar'].lower()}': {usd(top[col_gasto])} en promedio"
        estilo(fig, titulo, f"Gasto promedio en {nombre_gasto} por cliente, últimos 2 años", ancho_txt=40)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(autorange="reversed")
        mostrar(fig, "t1_barras")

    # --- Boxplot: distribución del gasto por segmento de ingreso ---
    with c2:
        segs = [s for s in ORDEN_SEG if s in f["Segmento ingreso"].astype(str).unique()]
        fig = px.box(
            f, x="Segmento ingreso", y=col_gasto, color="Segmento ingreso",
            category_orders={"Segmento ingreso": ORDEN_SEG},
            color_discrete_map={"Bajo": GRIS, "Medio-bajo": GRIS, "Medio-alto": GRIS, "Alto": VINO},
            points="outliers", labels={col_gasto: "Gasto (USD)", "Segmento ingreso": "Segmento de ingreso"},
        )
        med = f.groupby("Segmento ingreso", observed=True)[col_gasto].median()
        if "Alto" in med.index and "Bajo" in med.index:
            titulo = f"Con ingreso alto, el cliente típico gasta {usd(med['Alto'])}; con ingreso bajo, {usd(med['Bajo'])}"
        else:
            titulo = f"Gasto típico (mediana) por segmento de ingreso: hasta {usd(med.max())}"
        estilo(fig, titulo, f"Distribución del gasto en {nombre_gasto}. Ingreso alto = desde {usd(CORTE_ALTO)}/año", ancho_txt=40)
        fig.update_yaxes(tickprefix="$")
        mostrar(fig, "t1_box")

    # --- Dispersión: ingreso vs gasto, alto valor en vino ---
    c3, c4 = st.columns([3, 2])
    with c3:
        if len(f) > 0:
            puntos = f.assign(Segmento=f["Segmento valor"].astype(str))
            # ingreso desde el cual la mayoría (50%+) ya es de alto valor, por tramos de $10,000
            tramos = (puntos.assign(Tramo=(puntos["Income"] // 10_000) * 10_000)
                      .groupby("Tramo")["Segmento"].apply(lambda s: (s == "Alto valor").mean()))
            tramo_alto = tramos[tramos >= 0.5].index.min()
            fig = px.scatter(puntos, x="Income", y="Gasto alto valor", color="Segmento",
                             color_discrete_map={"Alto valor": VINO, "Resto": GRIS},
                             category_orders={"Segmento": ["Resto", "Alto valor"]},
                             labels={"Income": "Ingreso anual (USD)", "Gasto alto valor": "Gasto en vinos + exclusivos (USD)"},
                             hover_data={"Edad": True, "Tipo de hogar": True, "Segmento": False})
            if pd.notna(tramo_alto):
                titulo = f"Desde {usd(tramo_alto)} de ingreso, la mayoría de clientes ya es de alto valor"
            else:
                titulo = "Con estos filtros, en ningún tramo de ingreso la mayoría es de alto valor"
            estilo(fig, titulo, "Cada punto es un cliente · gasto en vinos + exclusivos, últimos 2 años",
                   alto=470, leyenda=True)
            if pd.notna(tramo_alto):
                fig.add_vline(x=tramo_alto, line_dash="dash", line_color=GRIS_OSC,
                              annotation_text=f"Desde {usd(tramo_alto)}", annotation_position="top right",
                              annotation_font_color=GRIS_OSC)
            fig.update_traces(marker=dict(size=6, opacity=0.8))
            fig.update_xaxes(tickprefix="$", tickformat=",.0f", showgrid=False)
            fig.update_yaxes(tickprefix="$", showgrid=False)
            mostrar(fig, "t1_dispersion")
        else:
            info("Con estos filtros no hay clientes para mostrar.")

    with c4:
        n_av = int((f["Segmento valor"] == "Alto valor").sum())
        av = f[f["Segmento valor"] == "Alto valor"]
        if n_av > 0:
            info(
                f"**Con los filtros actuales:** hay **{n_av:,} clientes de alto valor** "
                f"({pct(n_av / len(f))} del grupo filtrado). "
                f"Su ingreso promedio es **{usd(av['Income'].mean())}**, el **{pct((av['Kidhome'] == 0).mean(), 0)}** "
                f"no tiene niños pequeños en casa y el **{pct((av['Segmento ingreso'] == 'Alto').mean(), 0)}** está en el segmento de ingreso alto. "
                f"Gastan en promedio **{usd(av['Gasto alto valor'].mean())}** en vinos y exclusivos, "
                f"frente a **{usd(f.loc[f['Segmento valor'] == 'Resto', 'Gasto alto valor'].mean())}** del resto."
            )
        else:
            info("Con los filtros actuales no hay clientes de alto valor. Pruebe ampliar el rango de ingreso.")
        md(
            "**Cómo leer la dispersión:** cada punto es un cliente. A la derecha, gana más; arriba, gasta más en vinos y exclusivos. "
            "Los puntos vino son los clientes de alto valor. La línea punteada marca el ingreso desde el cual la mayoría ya es de alto valor."
        )

# =============================================================================
# PESTAÑA 2 · Canal
# =============================================================================
with tab2:
    md(
        "**Qué muestra:** por qué canal compran los clientes según su ingreso, y por dónde compra el cliente de alto valor. "
        "**Cómo leerla:** en vino, el canal que gana; en gris, los demás."
    )
    canales = {"Tienda": "NumStorePurchases", "Web": "NumWebPurchases", "Catálogo": "NumCatalogPurchases"}
    COLOR_T2 = {"Tienda": VINO, "Web": GRIS, "Catálogo": GRIS}
    # Respuesta en una línea, calculada con los filtros: lo primero que lee el gerente
    _av = f[f["Segmento valor"] == "Alto valor"]
    _d = _av if len(_av) > 0 else f
    _tot = pd.Series({c: _d[v].sum() for c, v in canales.items()})
    _top = _tot.idxmax()
    _seg = _tot.drop(_top).idxmax()
    st.markdown(
        f"<div style='background:#F7ECEF;border-left:6px solid {VINO};padding:14px 18px;border-radius:6px;"
        f"font-size:22px;color:#222;margin:6px 0 14px'>👉 <b>Al cliente de alto valor se le llega por "
        f"<span style='color:{VINO}'>{_top.lower()}</span></b>: {_tot[_top] / _tot.sum() * 100:.0f} de cada 100 compras. "
        f"Segundo canal: {_seg.lower()} ({_tot[_seg] / _tot.sum() * 100:.0f}).</div>",
        unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])

    # --- Línea: compras promedio por canal según ingreso ---
    with c1:
        bins = list(range(0, 130_001, 10_000))
        t = f.assign(Tramo=pd.cut(f["Income"], bins=bins, labels=[b + 5_000 for b in bins[:-1]]))
        g = t.groupby("Tramo", observed=True).agg(Clientes=("ID", "size"), **{c: (v, "mean") for c, v in canales.items()})
        g = g[g["Clientes"] >= 15].reset_index()  # tramos con muy pocos clientes generan ruido
        g["Tramo"] = g["Tramo"].astype(float)
        largo = g.melt(id_vars=["Tramo", "Clientes"], value_vars=list(canales), var_name="Canal", value_name="Compras")
        fig = px.line(largo, x="Tramo", y="Compras", color="Canal", markers=True, color_discrete_map=COLOR_T2,
                      labels={"Tramo": "Ingreso anual (USD)", "Compras": "Compras promedio por cliente"})
        fig.update_traces(hovertemplate="Ingreso ~%{x:$,.0f}<br>%{y:.1f} compras<extra>%{fullData.name}</extra>")
        alto_f = f[f["Segmento ingreso"] == "Alto"]
        if len(alto_f) > 0:
            tienda_a, web_a = alto_f["NumStorePurchases"].mean(), alto_f["NumWebPurchases"].mean()
            cat_a = alto_f["NumCatalogPurchases"].mean()
            if cat_a > web_a:
                titulo = (f"Con ingreso alto, la tienda domina ({tienda_a:.1f} compras) y el catálogo "
                          f"ya supera a la web ({cat_a:.1f} vs. {web_a:.1f})")
            else:  # con otros filtros el catálogo puede quedar debajo de la web
                titulo = (f"Con ingreso alto, la tienda domina ({tienda_a:.1f} compras), "
                          f"seguida de la web ({web_a:.1f}) y el catálogo ({cat_a:.1f})")
        else:
            canal_top = max(canales, key=lambda c: f[canales[c]].mean())
            titulo = f"En este grupo, el canal con más compras es {canal_top.lower()}"
        estilo(fig, titulo, "Compras promedio en 2 años, por tramos de ingreso de $10,000", leyenda=False, ancho_txt=42)
        # nombre al final de cada línea, en vez de una leyenda lejana
        fig.update_traces(selector=dict(name="Tienda"), line_width=4)
        for canal in canales:
            ult = largo[largo["Canal"] == canal].sort_values("Tramo").tail(1)
            if len(ult):
                fig.add_annotation(x=ult["Tramo"].iloc[0], y=ult["Compras"].iloc[0], text=f"<b>{canal}</b>",
                                   xanchor="left", xshift=8, showarrow=False,
                                   font=dict(color=VINO if canal == "Tienda" else GRIS_OSC, size=13))
        fig.update_layout(margin_r=80)
        if len(g) and g["Tramo"].min() <= CORTE_ALTO <= g["Tramo"].max() + 5_000:
            fig.add_vline(x=CORTE_ALTO, line_dash="dot", line_color=GRIS_OSC,
                          annotation_text=f"Ingreso alto ≥ {usd(CORTE_ALTO)}", annotation_position="top left",
                          annotation_font_color=GRIS_OSC)
        fig.update_xaxes(tickprefix="$", tickformat=",.0f")
        mostrar(fig, "t2_linea")

    # --- Dona: canal de compra del cliente de alto valor ---
    with c2:
        av = f[f["Segmento valor"] == "Alto valor"]
        sujeto = "del cliente de alto valor" if len(av) > 0 else "de este grupo"
        d = av if len(av) > 0 else f
        tot = pd.Series({c: d[v].sum() for c, v in canales.items()})
        top_c = tot.idxmax()
        fig = go.Figure(go.Pie(
            labels=tot.index, values=tot.values, hole=0.55, sort=False,
            marker=dict(colors=[VINO if c == top_c else ("#9E9E9E" if i % 2 else "#D0D0D0") for i, c in enumerate(tot.index)],
                        line=dict(color="white", width=2)),
            pull=[0.06 if c == top_c else 0 for c in tot.index], textinfo="label+percent",
            hovertemplate="%{label}: %{value:,} compras (%{percent})<extra></extra>",
        ))
        estilo(fig, f"El {pct(tot[top_c] / tot.sum(), 0)} de las compras {sujeto} es en {top_c.lower()}",
               "Participación de cada canal en el total de compras", ancho_txt=30)
        mostrar(fig, "t2_dona")

    c3, c4 = st.columns([3, 2])
    # --- Mapa de calor: % de compras por canal en cada segmento de ingreso ---
    with c3:
        h = f.groupby("Segmento ingreso", observed=True)[list(canales.values())].sum()
        h.columns = list(canales)
        h = h.div(h.sum(axis=1), axis=0) * 100
        fig = px.imshow(h, text_auto=".0f", color_continuous_scale=ESCALA, aspect="auto",
                        labels=dict(x="Canal", y="Segmento de ingreso", color="% compras"))
        fig.update_traces(texttemplate="%{z:.0f}%", hovertemplate="%{y} · %{x}: %{z:.1f}% de sus compras<extra></extra>")
        if "Alto" in h.index and "Bajo" in h.index:
            titulo = (f"La tienda gana en todos los segmentos de ingreso: "
                      f"entre {h['Tienda'].min():.0f}% y {h['Tienda'].max():.0f}% de las compras")
        else:
            titulo = "Reparto de compras por canal en cada segmento de ingreso"
        estilo(fig, titulo, "% de las compras de cada segmento que se hace en cada canal (cada fila suma 100%)", alto=380, ancho_txt=42)
        fig.update_coloraxes(showscale=False)
        mostrar(fig, "t2_calor")

    with c4:
        seg = f.groupby("Segmento ingreso", observed=True)["% compras web"].mean()
        texto = f"**Con los filtros actuales:** de cada 100 compras, **{k['web'] * 100:.0f}** se hacen por web. "
        if len(alto_f) > 0:
            texto += (f"En el segmento de ingreso alto, cada cliente hace en promedio "
                      f"**{alto_f['NumStorePurchases'].mean():.1f} compras en tienda**, "
                      f"**{alto_f['NumCatalogPurchases'].mean():.1f} por catálogo** y "
                      f"**{alto_f['NumWebPurchases'].mean():.1f} por web**. ")
        texto += f"**Recomendación:** poner el presupuesto en **{_top.lower()}** y reforzar con **{_seg.lower()}**."
        info(texto)
        md(
            "**Cómo leer el mapa de calor:** cada fila es un segmento de ingreso y suma 100%. "
            "Un color más oscuro indica que ese canal pesa más en las compras del segmento."
        )

# =============================================================================
# PESTAÑA 3 · Respuesta a campañas
# =============================================================================
with tab3:
    md(
        "**Qué muestra:** qué porcentaje de clientes aceptó cada campaña y qué tipo de cliente aceptó la última. "
        "**Cómo leerla:** la tasa de respuesta es el % de clientes del grupo que aceptó la oferta, así se comparan grupos de distinto tamaño."
    )
    c1, c2 = st.columns(2)

    # --- Lollipop: aceptación de cada campaña ---
    with c1:
        tasas = pd.Series({f"Campaña {i}": f[c].mean() for i, c in enumerate(CAMPANAS, 1)})
        tasas["Última campaña"] = f["Response"].mean()
        fig = go.Figure()
        for nombre, v in tasas.items():
            color = VINO if nombre == "Última campaña" else GRIS
            fig.add_trace(go.Scatter(x=[0, v], y=[nombre, nombre], mode="lines", line=dict(color=color, width=3), hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=tasas.values, y=tasas.index, mode="markers+text", text=[pct(v) for v in tasas.values],
            textposition="middle right", marker=dict(size=16, color=[VINO if n == "Última campaña" else GRIS for n in tasas.index]),
            hovertemplate="%{y}: %{x:.1%} aceptó<extra></extra>",
        ))
        mejor_prev = tasas.drop("Última campaña").max()
        r = veces(tasas["Última campaña"], mejor_prev)
        titulo = (f"La última campaña tuvo {r:.1f}x la aceptación de la mejor anterior"
                  if not pd.isna(r) else f"La última campaña tuvo {pct(tasas['Última campaña'])} de aceptación")
        estilo(fig, titulo, "% de clientes que aceptó cada campaña")
        fig.update_xaxes(visible=False, range=[0, tasas.max() * 1.45 + 0.01])
        fig.update_yaxes(autorange="reversed")
        mostrar(fig, "t3_lollipop")

    # --- Barras: respuesta según campañas previas aceptadas ---
    with c2:
        t = f.assign(Previas=f["Campañas previas aceptadas"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3 o más"}))
        g = t.groupby("Previas").agg(Tasa=("Response", "mean"), Clientes=("ID", "size")).reindex(["0", "1", "2", "3 o más"]).dropna().reset_index()
        prom = f["Response"].mean()
        fig = go.Figure(go.Bar(
            x=g["Previas"], y=g["Tasa"], marker_color=[VINO if v > prom else GRIS for v in g["Tasa"]],
            text=[pct(v, 0) for v in g["Tasa"]], textposition="outside", cliponaxis=False, customdata=g["Clientes"],
            hovertemplate="%{x} campañas previas: %{y:.1%} respondió (%{customdata} clientes)<extra></extra>",
        ))
        t0 = g.loc[g["Previas"] == "0", "Tasa"]
        t1 = t.loc[t["Campañas previas aceptadas"] >= 1, "Response"].mean()
        if len(t0) and not pd.isna(t1):
            titulo = f"Quien aceptó una campaña antes responde {veces(t1, t0.iloc[0]):.1f}x más ({pct(t1, 0)} vs. {pct(t0.iloc[0], 0)})"
        else:
            titulo = "Respuesta a la última campaña según campañas previas aceptadas"
        estilo(fig, titulo, "% que aceptó la última campaña, según cuántas de las 5 anteriores aceptó")
        linea_promedio(fig, prom, f"Promedio<br>{pct(prom)}")
        fig.update_yaxes(visible=False, range=[0, max(g["Tasa"].max(), prom) * 1.2 + 0.01])
        fig.update_xaxes(title="Campañas anteriores aceptadas")
        mostrar(fig, "t3_barras")

    c3, c4 = st.columns([3, 2])
    # --- Sunburst: educación → estado civil, color = tasa de respuesta ---
    with c3:
        s = f.groupby(["Educación", "Estado civil"]).agg(Clientes=("ID", "size"), Respuesta=("Response", "mean")).reset_index()
        s["Respuesta %"] = s["Respuesta"] * 100
        fig = px.sunburst(s, path=["Educación", "Estado civil"], values="Clientes", color="Respuesta %",
                          color_continuous_scale=ESCALA, range_color=[0, max(40, s["Respuesta %"].max())])
        fig.update_traces(hovertemplate="%{label}<br>%{value} clientes<br>Respuesta: %{color:.1f}%<extra></extra>",
                          insidetextorientation="radial")
        ed = f.groupby("Educación").filter(lambda x: len(x) >= 30).groupby("Educación")["Response"].mean()
        ec = f.groupby("Estado civil").filter(lambda x: len(x) >= 30).groupby("Estado civil")["Response"].mean()
        if len(ed) and len(ec):
            titulo = f"Responden más: educación '{ed.idxmax()}' ({pct(ed.max(), 0)}) y estado civil '{ec.idxmax()}' ({pct(ec.max(), 0)})"
        else:
            titulo = "Respuesta a la última campaña por educación y estado civil"
        estilo(fig, titulo, "Anillo interior: educación · exterior: estado civil · tamaño: clientes · color más oscuro: más respuesta", alto=500)
        fig.update_layout(coloraxis_colorbar=dict(title="% resp.", thickness=12, len=0.6))
        mostrar(fig, "t3_sunburst")

    with c4:
        av = f[f["Segmento valor"] == "Alto valor"]
        resto = f[f["Segmento valor"] == "Resto"]
        texto = f"**Con los filtros actuales:** respondió a la última campaña el **{pct(k['resp'])}** de los clientes ({int(f['Response'].sum())} de {len(f):,}). "
        if len(av) and len(resto):
            texto += (f"Entre los clientes de alto valor la respuesta fue **{pct(av['Response'].mean())}**, "
                      f"frente a **{pct(resto['Response'].mean())}** del resto. ")
        if len(ec):
            texto += f"El estado civil con menor respuesta es **{ec.idxmin()}** ({pct(ec.min(), 0)})."
        info(texto)
        md("**Cómo leer el sunburst:** haga clic en un nivel de educación para ver solo ese grupo; clic en el centro para volver.")

# =============================================================================
# PESTAÑA 4 · Pregunta propia
# =============================================================================
with tab4:
    st.subheader("¿Importa cuánto tiempo pasó desde la última compra para que el cliente acepte una oferta?")
    md(
        """
**Cómo surgió:** en la pestaña 3 vimos *quién* responde a las campañas. Pero el dataset trae una columna que nadie
usa en las preguntas del caso: `Recency`, los **días desde la última compra** del cliente. Nos preguntamos si, además
de *a quién*, importa *cuándo* se le envía la oferta.

**Para qué le sirve a la gerencia:** si los clientes que compraron hace poco responden mucho más, la próxima campaña
se puede programar justo después de cada compra, gastando el presupuesto en el momento en que el cliente está más dispuesto.
"""
    )
    c1, c2 = st.columns(2)

    # --- Área: tasa de respuesta según días desde la última compra ---
    with c1:
        t = f.assign(Tramo=pd.cut(f["Recency"], bins=range(-1, 100, 10), labels=[f"{i}-{i + 9}" for i in range(0, 100, 10)]))
        g = t.groupby("Tramo", observed=True).agg(Tasa=("Response", "mean"), Clientes=("ID", "size")).reset_index()
        g["Tramo"] = g["Tramo"].astype(str)
        prom = f["Response"].mean()
        fig = go.Figure(go.Scatter(
            x=g["Tramo"], y=g["Tasa"], mode="lines+markers", fill="tozeroy", line=dict(color=VINO, width=3),
            fillcolor="rgba(123,30,58,0.18)", marker=dict(size=7, color=VINO), customdata=g["Clientes"],
            hovertemplate="%{x} días: %{y:.1%} respondió (%{customdata} clientes)<extra></extra>",
        ))
        rec_s, lej_s = f.loc[f["Recency"] < 20, "Response"], f.loc[f["Recency"] >= 80, "Response"]
        reciente, lejano = rec_s.mean(), lej_s.mean()
        if len(rec_s) >= 20 and len(lej_s) >= 20 and lejano > 0:
            titulo = f"Quien compró hace menos de 20 días responde {veces(reciente, lejano):.1f}x más que quien lleva 80 o más"
        else:
            titulo = "Respuesta a la última campaña según días desde la última compra"
        estilo(fig, titulo, "% que aceptó la última campaña, por tramos de días desde su última compra")
        linea_promedio(fig, prom, f"Promedio<br>{pct(prom)}")
        fig.update_yaxes(tickformat=".0%")
        fig.update_xaxes(title="Días desde la última compra")
        mostrar(fig, "t4_area")

    # --- Barras agrupadas: recencia × segmento de valor ---
    with c2:
        g = f.groupby(["Recencia", "Segmento valor"], observed=True)["Response"].mean().reset_index()
        g["Recencia"] = g["Recencia"].astype(str)
        fig = px.bar(g, x="Recencia", y="Response", color="Segmento valor", barmode="group",
                     color_discrete_map={"Alto valor": VINO, "Resto": GRIS},
                     category_orders={"Segmento valor": ["Alto valor", "Resto"]},
                     text=[pct(v, 0) for v in g["Response"]],
                     labels={"Recencia": "Días desde la última compra", "Response": "Respuesta"})
        fig.update_traces(textposition="outside", cliponaxis=False, textfont_size=12,
                          hovertemplate="%{x} días: %{y:.1%}<extra>%{fullData.name}</extra>")
        combo = f.loc[(f["Segmento valor"] == "Alto valor") & (f["Recency"] < 20), "Response"]
        if len(combo) >= 15:
            titulo = f"Alto valor + compra en los últimos 20 días: {pct(combo.mean(), 0)} de respuesta ({len(combo)} clientes)"
        else:
            titulo = "Respuesta por días desde la última compra y segmento de valor"
        estilo(fig, titulo, "% que aceptó la última campaña", leyenda=True)
        fig.update_yaxes(visible=False, range=[0, g["Response"].max() * 1.2 + 0.01])
        mostrar(fig, "t4_barras")

    n_rec = int((f["Recency"] < 20).sum())
    info(
        f"**Con los filtros actuales:** {n_rec:,} clientes ({pct(n_rec / len(f), 0)}) compraron en los últimos 20 días; "
        f"de ellos respondió el **{pct(reciente)}**. Entre quienes llevan 80 días o más sin comprar respondió el **{pct(lejano)}**. "
        f"El promedio del grupo es **{pct(prom)}**."
    )
    st.caption(
        "Precaución: el dataset no dice en qué fecha fue la última campaña. Parte de las compras recientes podrían ser "
        "justamente la compra de quien aceptó la oferta, así que la relación puede ir en ambos sentidos. "
        "Por eso recomendamos probarlo con un piloto antes de aplicarlo a todos los clientes."
    )

# =============================================================================
# PESTAÑA 5 · Conclusiones y recomendaciones (calculadas sobre la base completa)
# =============================================================================
with tab5:
    st.caption(f"Cifras calculadas sobre la base completa limpia ({len(df):,} clientes), sin aplicar filtros.")
    b = df
    av_b, resto_b = b[b["Segmento valor"] == "Alto valor"], b[b["Segmento valor"] == "Resto"]
    sin_h = b.loc[b["Tipo de hogar"] == "Sin hijos", "Gasto alto valor"].mean()
    con_n = b.loc[b["Tipo de hogar"] == "Con niños", "Gasto alto valor"].mean()
    adol_h = b.loc[b["Tipo de hogar"] == "Solo adolescentes", "Gasto alto valor"].mean()
    alto_b = b[b["Segmento ingreso"] == "Alto"]
    canal_av = pd.Series({"tienda": av_b["NumStorePurchases"].sum(), "catálogo": av_b["NumCatalogPurchases"].sum(),
                          "web": av_b["NumWebPurchases"].sum()})
    canal_av = canal_av / canal_av.sum()
    cat_resto = resto_b["NumCatalogPurchases"].sum() / resto_b["Compras totales"].sum()
    web_resto = resto_b["NumWebPurchases"].sum() / resto_b["Compras totales"].sum()
    mb = b[b["Segmento ingreso"] == "Medio-bajo"]
    web_mb = mb["NumWebPurchases"].sum() / mb["Compras totales"].sum()
    r_prev1 = b.loc[b["Campañas previas aceptadas"] >= 1, "Response"].mean()
    r_prev0 = b.loc[b["Campañas previas aceptadas"] == 0, "Response"].mean()
    r_rec = b.loc[b["Recency"] < 20, "Response"].mean()
    r_lej = b.loc[b["Recency"] >= 80, "Response"].mean()

    st.subheader("Conclusiones")
    md(
        f"""
1. **El cliente de alto valor tiene ingresos altos y no tiene niños pequeños en casa.** Gana en promedio {usd(av_b['Income'].mean())} al año
   (vs. {usd(resto_b['Income'].mean())} del resto) y el {pct((av_b['Kidhome'] == 0).mean(), 0)} no tiene niños pequeños
   (vs. {pct((resto_b['Kidhome'] == 0).mean(), 0)} del resto). Los hogares sin hijos gastan {veces(sin_h, con_n):.1f}x más en vinos
   y exclusivos que los hogares con niños ({usd(sin_h)} vs. {usd(con_n)}); los que solo tienen adolescentes gastan casi lo mismo
   que los sin hijos ({usd(adol_h)}).
2. **Su canal principal es la tienda, y lo que lo distingue es el catálogo.** El {pct(canal_av['tienda'], 0)} de sus compras
   es en tienda y el {pct(canal_av['catálogo'], 0)} por catálogo (vs. {pct(cat_resto, 0)} en el resto de clientes).
   La web pesa {pct(canal_av['web'], 0)}, menos que en el resto ({pct(web_resto, 0)}).
3. **Quien ya aceptó una campaña vuelve a aceptar.** Responde el {pct(r_prev1, 0)} frente al {pct(r_prev0, 0)} de quien nunca aceptó.
4. **El momento importa (pregunta propia).** Quien compró hace menos de 20 días respondió {pct(r_rec, 0)}; quien lleva 80 días o más, {pct(r_lej, 0)}.
"""
    )
    st.subheader("Recomendaciones para la Gerencia de Marketing")
    md(
        f"""
1. **Concentrar el presupuesto de vinos y exclusivos en hogares sin niños pequeños con ingreso desde {usd(CORTE_ALTO)}**:
   son el núcleo del cliente de alto valor, que gasta en promedio {usd(av_b['Gasto alto valor'].mean())} en esos productos.
2. **Lanzar las ofertas de mayor valor en tienda y por catálogo**, donde el cliente de alto valor hace el
   {pct(canal_av['tienda'] + canal_av['catálogo'], 0)} de sus compras; el catálogo pesa {veces(canal_av['catálogo'], cat_resto):.1f}x más que en el resto.
   Dejar la web para el segmento de ingreso medio-bajo, donde es el {pct(web_mb, 0)} de las compras.
3. **Priorizar a los {int((b['Campañas previas aceptadas'] >= 1).sum()):,} clientes que ya aceptaron alguna campaña**:
   su respuesta ({pct(r_prev1, 0)}) es {veces(r_prev1, r_prev0):.1f}x la de quien nunca aceptó.
4. **Probar con un piloto el envío de la oferta en los primeros 20 días después de una compra**: la respuesta en esa
   ventana ({pct(r_rec, 0)}) es {veces(r_rec, r_lej):.1f}x la de los clientes que llevan 80 días o más sin comprar.
   El piloto confirma si el momento causa la respuesta (ver la precaución de la pestaña 4).
"""
    )
