"""
MISOR Andes · capa de presentación: tokens de diseño, CSS, íconos y componentes HTML.

Solo presentación: nada de aquí calcula pronósticos. La lógica está en andes.py y utils.py.

Sistema
  · Color: tinta + escala de grises frías y UN acento (glaciar). La severidad se comunica con tono + ícono
    (check / triángulo / octágono), nunca solo con un fondo saturado.
  · Tipo: Barlow (interfaz) y Barlow Semi Condensed (cifras, tablas; tabular-nums). Escala 12/14/16/20/28/44.
  · Espacio: múltiplos de 4 px. Radio único de 6 px. Sin sombras: la elevación se marca con reglas de 1 px.
  · Íconos: Lucide (línea de 1.75), un solo peso. Los emojis no transmiten información en la interfaz.
"""
from html import escape

import pandas as pd

# ---------------------------------------------------------------- tokens
TINTA = "#17222C"       # texto principal
GRAFITO = "#4B5866"     # texto secundario
NIEBLA = "#5F6B76"      # texto terciario (≥4.7:1 en todos los fondos, AA)
REGLA = "#DDE2E7"       # bordes y separadores
LIENZO = "#F4F6F7"      # fondo de página
SUPERFICIE = "#FFFFFF"  # fondo de tablas y notas
ACENTO = "#0B6A8F"      # glaciar: acción, selección, "bueno"
ACENTO_SUAVE = "#EAF3F7"
OCRE = "#96550A"        # "con cuidado" (≥5:1 en todos los fondos)
ROJO = "#B42318"        # "no subir"

SEV = {"Bueno": (ACENTO, "circle-check"), "Regular": (OCRE, "triangle-alert"), "Malo": (ROJO, "octagon-x")}

FUENTE_UI = "Barlow, system-ui, -apple-system, 'Segoe UI', sans-serif"
FUENTE_NUM = "'Barlow Semi Condensed', Barlow, system-ui, sans-serif"

# ---------------------------------------------------------------- íconos (Lucide, ISC)
_LUCIDE = {
    "circle-check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "triangle-alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
                      '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "octagon-x": '<path d="M2.586 16.726A2 2 0 0 1 2 15.312V8.688a2 2 0 0 1 .586-1.414l4.688-4.688A2 2 0 0 1 '
                 '8.688 2h6.624a2 2 0 0 1 1.414.586l4.688 4.688A2 2 0 0 1 22 8.688v6.624a2 2 0 0 1-.586 '
                 '1.414l-4.688 4.688a2 2 0 0 1-1.414.586H8.688a2 2 0 0 1-1.414-.586z"/><path d="m15 9-6 6"/>'
                 '<path d="m9 9 6 6"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/>'
           '<path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/>'
           '<path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    "sun-moon": '<path d="M12 8a2.83 2.83 0 0 0 4 4 4 4 0 1 1-4-4"/><path d="M12 2v2"/><path d="M12 20v2"/>'
                '<path d="m4.9 4.9 1.4 1.4"/><path d="m17.7 17.7 1.4 1.4"/><path d="M2 12h2"/><path d="M20 12h2"/>'
                '<path d="m6.3 17.7-1.4 1.4"/><path d="m19.1 4.9-1.4 1.4"/>',
    "cloud": '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
    "cloud-sun": '<path d="M12 2v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="M20 12h2"/>'
                 '<path d="m19.07 4.93-1.41 1.41"/><path d="M15.947 12.65a4 4 0 0 0-5.925-4.128"/>'
                 '<path d="M13 22H7a5 5 0 1 1 4.9-6H13a3 3 0 0 1 0 6Z"/>',
    "cloud-snow": '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M8 15h.01"/>'
                  '<path d="M8 19h.01"/><path d="M12 17h.01"/><path d="M12 21h.01"/><path d="M16 15h.01"/>'
                  '<path d="M16 19h.01"/>',
    "cloud-rain": '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M16 14v6"/>'
                  '<path d="M8 14v6"/><path d="M12 16v6"/>',
    "cloud-lightning": '<path d="M6 16.326A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 .5 8.973"/>'
                       '<path d="m13 12-3 5h4l-3 5"/>',
    "cloud-fog": '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/><path d="M16 17H7"/>'
                 '<path d="M17 21H9"/>',
    "wind": '<path d="M12.8 19.6A2 2 0 1 0 14 16H2"/><path d="M17.5 8a2.5 2.5 0 1 1 2 4H2"/>'
            '<path d="M9.8 4.4A2 2 0 1 1 11 8H2"/>',
    "snowflake": '<path d="m10 20-1.25-2.5L6 18"/><path d="M10 4 8.75 6.5 6 6"/><path d="m14 20 1.25-2.5L18 18"/>'
                 '<path d="m14 4 1.25 2.5L18 6"/><path d="m17 21-3-6h-4"/><path d="m17 3-3 6 1.5 3"/>'
                 '<path d="M2 12h6.5L10 9"/><path d="m20 10-1.5 2 1.5 2"/><path d="M22 12h-6.5L14 15"/>'
                 '<path d="m4 10 1.5 2L4 14"/><path d="m7 21 3-6-1.5-3"/><path d="m7 3 3 6h4"/>',
    "thermometer": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "thermometer-sun": '<path d="M12 9a4 4 0 0 0-2 7.5"/><path d="M12 3v2"/><path d="m6.6 18.4-1.4 1.4"/>'
                       '<path d="M20 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/><path d="M4 13H2"/>'
                       '<path d="M6.34 7.34 4.93 5.93"/>',
    "mountain": '<path d="m8 3 4 8 5-5 5 15H2L8 3z"/>',
    "mountain-snow": '<path d="m8 3 4 8 5-5 5 15H2L8 3z"/>'
                     '<path d="M4.14 15.08c2.62-1.57 5.24-1.43 7.86.42 2.74 1.94 5.49 2 8.23.19"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "droplets": '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 '
                '2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 '
                '14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>',
    "eye-off": '<path d="M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 '
               '2.49"/><path d="M14.084 14.158a3 3 0 0 1-4.242-4.242"/><path d="M17.479 17.499a10.75 10.75 0 0 1'
               '-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143"/><path d="m2 2 20 20"/>',
    "arrow-up": '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
    "signpost": '<path d="M12 13v8"/><path d="M12 3v3"/><path d="M18 6a2 2 0 0 1 1.387.56l2.307 2.22a1 1 0 0 1 '
                '0 1.44l-2.307 2.22A2 2 0 0 1 18 13H6a2 2 0 0 1-1.387-.56l-2.306-2.22a1 1 0 0 1 0-1.44l2.306'
                '-2.22A2 2 0 0 1 6 6z"/>',
    "sunrise": '<path d="M12 2v8"/><path d="m4.93 10.93 1.41 1.41"/><path d="M2 18h2"/><path d="M20 18h2"/>'
               '<path d="m19.07 10.93-1.41 1.41"/><path d="M22 22H2"/><path d="m8 6 4-4 4 4"/>'
               '<path d="M16 18a4 4 0 0 0-8 0"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "flask": '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069'
             '-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
}

# andes.py devuelve emojis como "ícono del día" y del cielo por tramo; aquí se traducen a íconos de línea.
EMOJI_A_ICONO = {
    "⛈️": ("cloud-lightning", "tormenta"), "🌬️❄️": ("wind", "ventisca"), "🌨️": ("cloud-snow", "nevada"),
    "🌧️": ("cloud-rain", "lluvia"), "🌬️": ("wind", "viento"), "🏔️": ("mountain", "sin datos de cielo"),
    "☀️": ("sun", "despejado"), "🌤️": ("cloud-sun", "parcial"), "☁️": ("cloud", "nublado"),
    "✨": ("sun-moon", "despejado"), "⛅": ("cloud-sun", "parcial"),
}

GRADOS = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SO": 225, "O": 270, "NO": 315}


def icono(nombre, titulo=None, clase=""):
    t = f"<title>{escape(titulo)}</title>" if titulo else ""
    aria = 'role="img"' if titulo else 'aria-hidden="true"'
    return (f'<svg class="ic {clase}" viewBox="0 0 24 24" {aria} fill="none" stroke="currentColor" '
            f'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">{t}{_LUCIDE[nombre]}</svg>')


def icono_emoji(emoji):
    nombre, texto = EMOJI_A_ICONO.get(emoji, ("cloud", ""))
    return icono(nombre, texto)


def flecha_viento(dir_cardinal):
    """Flecha que apunta hacia DONDE va el viento (sopla desde dir_cardinal)."""
    g = (GRADOS.get(str(dir_cardinal), 0) + 180) % 360
    return (f'<span class="flecha" style="transform:rotate({g}deg)" '
            f'title="viento del {escape(str(dir_cardinal))}">{icono("arrow-up")}</span>')


def sev(estado, texto=None):
    c, nombre = SEV[estado]
    return f'<span class="sev" style="color:{c}">{icono(nombre)}{escape(texto or estado)}</span>'


def num(x, dec=0):
    """Número con signo menos tipográfico (U+2212), más legible que el guion."""
    s = f"{float(x):.{dec}f}"
    if s in ("-0", "-0.0"):
        s = s[1:]
    return s.replace("-", "−")


def mil(x):
    return f"{x:,.0f}".replace(",", " ")


def nota(html, tipo="info", icono_nombre=None):
    """Nota en línea: borde izquierdo de 3 px con el tono del tipo, fondo blanco, sin cajas de color."""
    c, ic = {"info": (NIEBLA, None), "alerta": (OCRE, "triangle-alert"), "plan": (ACENTO, None),
             "demo": (NIEBLA, None)}[tipo]
    ic = icono_nombre or ic   # solo las alertas llevan ícono: el resto sería decoración
    marca = f'<span class="nota-ic" style="color:{c}">{icono(ic)}</span>' if ic else ""
    return f'<div class="nota" style="--c:{c}">{marca}<div>{html}</div></div>'


def es_nan(x):
    try:
        return x is None or pd.isna(x)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- CSS global
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@500;600&display=swap');
:root {
  --tinta:#17222C; --grafito:#4B5866; --niebla:#5F6B76; --regla:#DDE2E7; --lienzo:#F4F6F7; --sup:#FFFFFF;
  --acento:#0B6A8F; --acento-suave:#EAF3F7; --ocre:#96550A; --rojo:#B42318;
  --f-ui: Barlow, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --f-num: 'Barlow Semi Condensed', Barlow, system-ui, sans-serif;
  --r: 6px;
}
/* Tipografía global (los íconos de Streamlit usan su propia fuente: no se tocan) */
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"],
.stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]) { font-family: var(--f-ui); }
.stApp { color: var(--tinta); }
.stApp [data-testid="stMarkdownContainer"] p { font-size: 16px; line-height: 1.5; }
.block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1120px; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--grafito) !important; font-size: 14px !important; }
[data-testid="stMetricValue"] { font-family: var(--f-num); font-variant-numeric: tabular-nums; }

/* Controles nativos: un radio, alto táctil de 44 px, sin sombras */
.stButton button, .stDownloadButton button, .stLinkButton a {
  border-radius: var(--r) !important; min-height: 44px; font-weight: 500 !important; box-shadow: none !important;
  border: 1px solid var(--regla) !important; background: var(--sup) !important; color: var(--tinta) !important; }
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {
  border-color: var(--acento) !important; color: var(--acento) !important; }
[data-testid="stExpander"] details { border-radius: var(--r); border-color: var(--regla); background: var(--sup); }
[data-testid="stExpander"] summary p { font-weight: 500; }
.stTabs [role="tablist"] { gap: 24px; overflow-x: auto; scrollbar-width: none; }
.stTabs [data-testid="stTab"] { padding: 8px 4px; min-height: 44px; min-width: 44px; justify-content: center; }
.stTabs [data-testid="stTab"] p { font-size: 16px; font-weight: 500; }
.stTabs [data-testid="stTab"][aria-selected="false"] p { color: var(--grafito); }
.stTabs [role="tabpanel"] { padding-top: 16px; }

/* Controles táctiles ≥44 px (con guantes): selector de ruta, ajustes, chips de día */
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] { min-height: 44px; }
[data-testid="stPopoverButton"] { min-height: 44px; }
[data-testid="stButtonGroup"] button { min-height: 44px; padding-left: 14px; padding-right: 14px; }
[data-testid="stExpander"] summary { min-height: 44px; }
.ayuda { color: var(--grafito); font-size: 14px; }
.offline { margin: 8px 0 0; color: var(--grafito); font-size: 14px; max-width: 80ch; }

/* Íconos */
.ic { width: 1.05em; height: 1.05em; vertical-align: -0.17em; flex: none; }
.flecha { display: inline-flex; color: var(--grafito); transition: none; }
.sev { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }

/* Encabezado */
.marca { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
.marca svg { width: 32px; height: 32px; color: var(--tinta); }
.marca b { display: block; font: 600 20px/1.2 var(--f-ui); letter-spacing: -0.005em; }
.marca span { color: var(--grafito); font-size: 14px; }
.ficha-ruta { display: flex; flex-wrap: wrap; gap: 8px 32px; margin: 8px 0 4px; }
.ficha-ruta div { display: flex; flex-direction: column; }
.ficha-ruta small { color: var(--grafito); font-size: 13px; line-height: 1.4; }
.ficha-ruta b { font: 600 16px/1.3 var(--f-num); font-variant-numeric: tabular-nums; }
.nota-ruta { color: var(--grafito); font-size: 14px; margin: 4px 0 0; max-width: 72ch; }

/* Veredicto: lo único grande de la pantalla */
.veredicto { margin: 32px 0 8px; padding-top: 24px; border-top: 1px solid var(--regla); }
.veredicto .lbl { color: var(--grafito); font-size: 14px; }
.veredicto .fecha { font: 600 44px/1.05 var(--f-num); letter-spacing: -0.015em; margin: 4px 0 8px; }
.veredicto .estado { font-size: 20px; }
.veredicto .estado .ic { width: 22px; height: 22px; }
.veredicto .ventana { display: flex; gap: 8px; align-items: baseline; font-size: 16px; margin-top: 8px; }
.veredicto .ventana .ic { color: var(--grafito); }
.lectura { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 16px 24px;
  margin: 24px 0 16px; padding: 16px 0; border-top: 1px solid var(--regla); border-bottom: 1px solid var(--regla); }
.lectura .k { color: var(--grafito); font-size: 14px; }
.lectura .v { display: flex; gap: 6px; align-items: center; font: 600 28px/1.15 var(--f-num);
  font-variant-numeric: tabular-nums; margin-top: 4px; }
.lectura .v small { font: 500 16px var(--f-num); color: var(--grafito); }
.lectura .s { color: var(--grafito); font-size: 14px; line-height: 1.35; }
.lectura .flecha .ic { width: 20px; height: 20px; }
.motivos { color: var(--grafito); font-size: 14px; max-width: 72ch; margin: 0 0 24px; }

/* Notas */
.nota { display: flex; gap: 12px; align-items: flex-start; padding: 12px 16px; margin: 8px 0 16px;
  background: var(--sup); border: 1px solid var(--regla); border-left: 3px solid var(--c); border-radius: var(--r);
  font-size: 14px; line-height: 1.5; max-width: 80ch; }
.nota-ic { padding-top: 1px; }
.nota-ic .ic { width: 18px; height: 18px; }

/* Tablas técnicas */
.h-seccion { font: 600 20px/1.3 var(--f-ui); margin: 32px 0 12px; }
.tabla { overflow-x: auto; -webkit-overflow-scrolling: touch; border: 1px solid var(--regla); border-radius: var(--r);
  background: var(--sup); }
.tabla table { border-collapse: collapse; width: 100%; min-width: 760px; font-size: 14px; }
.tabla th { text-align: left; font-weight: 500; font-size: 13px; color: var(--niebla); padding: 8px 12px;
  border-bottom: 1px solid var(--regla); white-space: nowrap; background: var(--sup); }
.tabla td { padding: 12px; border-bottom: 1px solid var(--regla); vertical-align: top; line-height: 1.35; }
.tabla tr:last-child td { border-bottom: 0; }
.tabla td.n, .tabla .num { font-family: var(--f-num); font-variant-numeric: tabular-nums; white-space: nowrap; }
.tabla .g { font-weight: 600; font-size: 16px; }
.tabla .s { display: block; color: var(--grafito); font-size: 14px; font-family: var(--f-ui); }
.tabla th:first-child, .tabla td:first-child { position: sticky; left: 0; z-index: 1; background: var(--sup);
  box-shadow: 1px 0 0 var(--regla); }
.tabla tr.mejor td { background: var(--acento-suave); }
.tabla tr.mejor td:first-child { background: var(--acento-suave); box-shadow: inset 3px 0 0 var(--acento), 1px 0 0 var(--regla); }
.tabla .dia b { display: block; font-weight: 600; }
.tabla .marca-mejor { display: block; color: var(--acento); font-size: 14px; font-weight: 600; }
.tabla table.dias { min-width: 860px; }
.tabla tr.con-sub td { border-bottom: 0; padding-bottom: 4px; }
.tabla tr.sub td { padding-top: 0; }
.tabla .avisos { display: flex; flex-wrap: wrap; gap: 4px 20px; color: var(--tinta); font-size: 14px; }
.tabla .avisos span { display: inline-flex; gap: 6px; align-items: center; }
.tabla .avisos .ic { color: var(--ocre); }
.tabla .ventana { min-width: 160px; max-width: 230px; }
.tabla .dia { min-width: 128px; }
.tabla .dia-fila { display: flex; gap: 10px; align-items: flex-start; }
.tabla .cielo .ic { width: 22px; height: 22px; color: var(--grafito); }
.tabla .cond { min-width: 168px; }
.tabla .cond .sev { white-space: nowrap; align-items: baseline; }
.tabla .cond .sev .ic { align-self: center; }
.tabla.alt table { min-width: 640px; }
.tabla.alt td { min-width: 128px; }
.tabla.alt td:first-child { min-width: 132px; }
.tabla .viento { display: inline-flex; gap: 4px; align-items: center; font-size: 14px; color: var(--grafito); }
.pista-movil { display: none; color: var(--grafito); font-size: 14px; margin-top: 8px; }
.leyenda { color: var(--grafito); font-size: 14px; margin-top: 12px; max-width: 90ch; line-height: 1.5; }
.leyenda .ic { color: var(--grafito); }
.texto-guia { color: var(--grafito); font-size: 14px; max-width: 72ch; margin-bottom: 16px; }
.sol { display: flex; gap: 8px; align-items: baseline; font-size: 14px; color: var(--grafito); margin-top: 16px; }

.pie { color: var(--grafito); font-size: 14px; margin-top: 48px; padding-top: 16px; border-top: 1px solid var(--regla); }
.pie a { color: var(--grafito); }

/* Móvil: el veredicto se compacta, las tablas hacen scroll horizontal con la primera columna fija */
@media (max-width: 640px) {
  .block-container { padding-left: 16px; padding-right: 16px; padding-top: 2.5rem; }
  .veredicto { margin-top: 24px; }
  .veredicto .fecha { font-size: 34px; }
  .lectura { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .lectura .v { font-size: 24px; }
  .ficha-ruta { gap: 8px 20px; }
  .pista-movil { display: block; }
  /* Los avisos acompañan el scroll: quedan siempre dentro de la parte visible de la tabla */
  .tabla tr.sub .avisos { position: sticky; left: 140px; max-width: calc(100vw - 196px); flex-direction: column; }
  .stTabs [role="tablist"] { gap: 16px; }
  .stTabs [data-testid="stTab"] p { font-size: 15px; white-space: nowrap; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""

MARCA = ('<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" '
         'aria-hidden="true"><path d="M3 26 12 9l5 9 3-5 9 13Z"/><path d="m9.4 14 2.6 2 2.2-2.4"/></svg>')


# ---------------------------------------------------------------- español llano
DIR_LARGO = {"N": "norte", "NE": "noreste", "E": "este", "SE": "sureste", "S": "sur", "SO": "suroeste",
             "O": "oeste", "NO": "noroeste"}

# Escala alpina francesa, la que usan los guías de la Cordillera Blanca
DIFICULTAD = {"Fácil": "fácil", "F/PD": "fácil a poco difícil", "PD": "poco difícil", "PD+": "poco difícil, exigente",
              "PD+/AD": "poco difícil a algo difícil", "AD/D": "algo difícil a difícil"}


def dir_largo(d):
    return DIR_LARGO.get(str(d), str(d))


def dificultad_txt(g):
    """'PD' -> 'PD (poco difícil)'; 'Fácil' queda igual."""
    t = DIFICULTAD.get(g)
    return g if t is None or t == g.lower() else f"{g} ({t})"
