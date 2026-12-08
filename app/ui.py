"""
MISOR Andes · capa de presentación: tokens de diseño, CSS, íconos y componentes HTML.

Solo presentación: nada de aquí calcula pronósticos. La lógica está en andes.py y utils.py.

Sistema
  · Tipo: Montserrat (Google Fonts) como ÚNICA familia, también en gráficos. Pesos: 700 titulares y dato
    principal, 600 datos y rótulos fuertes, 400 texto de apoyo. Cifras con tabular-nums.
  · Color: tinta + grises fríos. Severidad: tres niveles, UN tono cada uno (verde bosque / ocre / rojo apagado)
    con su tinte suave; siempre con ícono + texto. El glaciar solo marca selección y "Mejor día".
  · Forma: tarjetas blancas, borde de 1 px, radio 12 px (controles 8 px, badges en píldora), sombra mínima.
  · Íconos: Lucide (línea 1.75), un solo set y un solo peso. Ningún emoji transmite información.
  · Movimiento: solo la tarjeta de día se eleva 1 px al pasar el cursor; nada con prefers-reduced-motion.
"""
from html import escape
from urllib.parse import quote

import pandas as pd

# ---------------------------------------------------------------- tokens
TINTA = "#17222C"       # texto principal
GRAFITO = "#4B5866"     # texto secundario (7.3:1)
NIEBLA = "#5F6B76"      # texto terciario (≥4.7:1 en todos los fondos, AA)
REGLA = "#E1E6EA"       # bordes y separadores
LIENZO = "#F4F6F7"      # fondo de página
SUPERFICIE = "#FFFFFF"  # tarjetas
PANEL = "#ECEFF1"       # franjas neutras (avisos de la semana, nota de ruta)
ACENTO = "#0B6A8F"      # glaciar: selección, "Mejor día"
ACENTO_SUAVE = "#EAF3F7"
VERDE = "#1E7A4C"       # "Buen día para subir" (4.8:1 sobre su tinte)
VERDE_SUAVE = "#EAF5EE"
OCRE = "#96550A"        # "Se puede, con cuidado" (5.2:1 sobre su tinte)
OCRE_SUAVE = "#FBF1E3"
ROJO = "#B42318"        # "Mejor no subir" (5.8:1 sobre su tinte)
ROJO_SUAVE = "#FCEDEB"

# estado -> (tono, tinte, ícono)
SEV = {"Bueno": (VERDE, VERDE_SUAVE, "circle-check"), "Regular": (OCRE, OCRE_SUAVE, "triangle-alert"),
       "Malo": (ROJO, ROJO_SUAVE, "octagon-x")}

FUENTE_UI = "Montserrat, system-ui, -apple-system, 'Segoe UI', sans-serif"
FUENTE_NUM = FUENTE_UI   # una sola familia; las cifras usan tabular-nums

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
    "alarm-clock": '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2 2"/><path d="M5 3 2 6"/><path d="m22 6-3-3"/>'
                   '<path d="M6.38 18.7 4 21"/><path d="M17.64 18.67 20 21"/>',
    "calendar": '<path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/>'
                '<path d="M3 10h18"/>',
    "droplets": '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 '
                '2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 '
                '14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 '
               '0 0 7 7z"/>',
    "eye": '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1'
           '-19.876 0"/><circle cx="12" cy="12" r="3"/>',
    "eye-off": '<path d="M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 '
               '2.49"/><path d="M14.084 14.158a3 3 0 0 1-4.242-4.242"/><path d="M17.479 17.499a10.75 10.75 0 0 1'
               '-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143"/><path d="m2 2 20 20"/>',
    "arrow-up": '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
    "signpost": '<path d="M12 13v8"/><path d="M12 3v3"/><path d="M18 6a2 2 0 0 1 1.387.56l2.307 2.22a1 1 0 0 1 '
                '0 1.44l-2.307 2.22A2 2 0 0 1 18 13H6a2 2 0 0 1-1.387-.56l-2.306-2.22a1 1 0 0 1 0-1.44l2.306'
                '-2.22A2 2 0 0 1 6 6z"/>',
    "shield-check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 '
                    '4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
                    '<path d="m9 12 2 2 4-4"/>',
    "footprints": '<path d="M4 16v-2.38C4 11.5 2.97 10.5 3 8c.03-2.72 1.49-6 4.5-6C9.37 2 10 3.8 10 5.5c0 3.11-2 '
                  '5.66-2 8.68V16a2 2 0 1 1-4 0Z"/><path d="M20 20v-2.38c0-2.12 1.03-3.12 1-5.62-.03-2.72-1.49-6'
                  '-4.5-6C14.63 6 14 7.8 14 9.5c0 3.11 2 5.66 2 8.68V20a2 2 0 1 0 4 0Z"/><path d="M16 17h4"/>'
                  '<path d="M4 13h4"/>',
    "trending-up": '<path d="M22 7 13.5 15.5 8.5 10.5 2 17"/><path d="M16 7h6v6"/>',
    "map-pin": '<path d="M20 10c0 4.993-5.539 10.193-7.399 11.799a1 1 0 0 1-1.202 0C9.539 20.193 4 14.993 4 10a8 8 0 0 '
               '1 16 0"/><circle cx="12" cy="10" r="3"/>',
    "sliders": '<path d="M21 4h-7"/><path d="M10 4H3"/><path d="M21 12h-9"/><path d="M8 12H3"/><path d="M21 20h-5"/>'
               '<path d="M12 20H3"/><path d="M14 2v4"/><path d="M8 10v4"/><path d="M16 18v4"/>',
    "lightbulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 '
                 '1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "wifi-off": '<path d="M12 20h.01"/><path d="M8.5 16.429a5 5 0 0 1 7 0"/><path d="M5 12.859a10 10 0 0 1 5.17-2.69"/>'
                '<path d="M19 12.859a10 10 0 0 0-2.007-1.523"/><path d="M2 8.82a15 15 0 0 1 4.177-2.643"/>'
                '<path d="M22 8.82a15 15 0 0 0-11.288-3.764"/><path d="m2 2 20 20"/>',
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


def icono_emoji(emoji, clase=""):
    nombre, texto = EMOJI_A_ICONO.get(emoji, ("cloud", ""))
    return icono(nombre, texto, clase)


def _svg_uri(nombre, color=TINTA):
    """Ícono Lucide como data-URI, para decorar controles nativos de Streamlit desde CSS."""
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='{color}' "
           f"stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'>"
           + _LUCIDE[nombre].replace('"', "'") + "</svg>")
    return f'url("data:image/svg+xml,{quote(svg)}")'


def flecha_viento(dir_cardinal):
    """Flecha que apunta hacia DONDE va el viento (sopla desde dir_cardinal)."""
    g = (GRADOS.get(str(dir_cardinal), 0) + 180) % 360
    return (f'<span class="flecha" style="transform:rotate({g}deg)" '
            f'title="viento del {escape(str(dir_cardinal))}">{icono("arrow-up")}</span>')


def sev(estado, texto=None):
    """Estado en línea: ícono + texto en el tono de su severidad (para frases y tablas)."""
    c, _, nombre = SEV[estado]
    return f'<span class="sev" style="color:{c}">{icono(nombre)}{escape(texto or estado)}</span>'


def badge(estado, texto=None):
    """Estado como píldora: tono sobre su tinte, con ícono. Es el único lugar donde la severidad lleva fondo."""
    c, t, nombre = SEV[estado]
    return (f'<span class="badge" style="color:{c};background:{t}">{icono(nombre)}'
            f'{escape(texto or estado)}</span>')


def num(x, dec=0):
    """Número con signo menos tipográfico (U+2212), más legible que el guion."""
    s = f"{float(x):.{dec}f}"
    if s in ("-0", "-0.0"):
        s = s[1:]
    return s.replace("-", "−")


def mil(x):
    return f"{x:,.0f}".replace(",", " ")


def nota(html, tipo="info", icono_nombre=None):
    """Aviso en tarjeta. 'alerta' lleva el tono y tinte de 'con cuidado'; el resto es neutro.
    Solo las alertas llevan ícono por defecto: en una nota neutra sería decoración."""
    c, t, ic = {"info": (NIEBLA, SUPERFICIE, None), "alerta": (OCRE, OCRE_SUAVE, "triangle-alert"),
                "plan": (ACENTO, SUPERFICIE, None), "demo": (NIEBLA, SUPERFICIE, None)}[tipo]
    ic = icono_nombre or ic
    marca = f'<span class="nota-ic" style="color:{c}">{icono(ic)}</span>' if ic else ""
    return f'<div class="nota" style="--c:{c};--t:{t}">{marca}<div>{html}</div></div>'


def es_nan(x):
    try:
        return x is None or pd.isna(x)
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- CSS global
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');
:root {
  --tinta:#17222C; --grafito:#4B5866; --niebla:#5F6B76; --regla:#E1E6EA; --lienzo:#F4F6F7; --sup:#FFFFFF;
  --panel:#ECEFF1; --acento:#0B6A8F; --acento-suave:#EAF3F7; --ocre:#96550A; --rojo:#B42318; --verde:#1E7A4C;
  --f: Montserrat, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --r: 12px; --r-ctl: 8px;
  --sombra: 0 1px 2px rgba(23, 34, 44, .04);
}

/* ---------- Tipografía: Montserrat en todo (los íconos de Streamlit usan su propia fuente) ---------- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"],
.stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]) { font-family: var(--f); }
.stApp { color: var(--tinta); }
.stApp [data-testid="stMarkdownContainer"] p { font-size: 16px; line-height: 1.55; }
.block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 1200px; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--grafito) !important; font-size: 14px !important;
  opacity: 1 !important; }   /* Streamlit le pone opacity .6 y el gris cae bajo AA */
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-weight: 600; }
.ic { width: 1.1em; height: 1.1em; vertical-align: -0.18em; flex: none; }
.flecha { display: inline-flex; color: var(--grafito); }
.sev { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }

/* ---------- Controles nativos: 44 px táctiles, radio 8 px, sin sombras ---------- */
.stButton button, .stDownloadButton button, .stLinkButton a {
  border-radius: var(--r-ctl) !important; min-height: 44px; font-weight: 600 !important; box-shadow: none !important;
  border: 1px solid var(--regla) !important; background: var(--sup) !important; color: var(--tinta) !important; }
.stButton button:hover, .stDownloadButton button:hover, .stLinkButton a:hover {
  border-color: var(--acento) !important; color: var(--acento) !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="group"] {
  min-height: 48px; border-radius: var(--r-ctl); }
[data-testid="stSelectbox"] [role="group"] { padding-left: 40px;
  background-image: {{PIN}}; background-repeat: no-repeat; background-position: 12px center; background-size: 20px; }
[data-testid="stPopoverButton"] { min-height: 48px; border-radius: var(--r-ctl) !important; gap: 8px; }
[data-testid="stPopoverButton"]::before { content: ""; width: 20px; height: 20px; flex: none;
  background: {{SLIDERS}} center / 20px no-repeat; }
[data-testid="stButtonGroup"] button { min-height: 44px; padding-left: 14px; padding-right: 14px; }
[data-testid="stExpander"] details { border-radius: var(--r); border-color: var(--regla); background: var(--sup); }
[data-testid="stExpander"] summary { min-height: 44px; }
[data-testid="stExpander"] summary p { font-weight: 600; }
.stTabs [role="tablist"] { gap: 24px; overflow-x: auto; scrollbar-width: none; }
.stTabs [data-testid="stTab"] { padding: 8px 4px; min-height: 44px; min-width: 44px; justify-content: center;
  flex: 0 0 auto; }   /* nunca más angostas que su texto: así no se montan */
.stTabs [data-testid="stTab"] p { font-size: 16px; font-weight: 600; white-space: nowrap; }
.stTabs [data-testid="stTab"][aria-selected="false"] p { color: var(--grafito); font-weight: 500; }
.stTabs [role="tabpanel"] { padding-top: 16px; }
.stApp [data-testid="stMarkdownContainer"] h4.graf-t { font: 600 16px/1.35 var(--f) !important; margin: 20px 0 4px;
  padding: 0; color: var(--tinta); letter-spacing: 0; }

/* Botones: el texto se parte en varias líneas antes que salirse (letra grande del sistema, pantallas angostas) */
.stButton button p, .stDownloadButton button p, .stLinkButton a p, [data-testid="stPopoverButton"] p {
  white-space: normal !important; text-align: center; overflow-wrap: anywhere; }
.stButton button, .stDownloadButton button, .stLinkButton a { height: auto !important; padding-top: 8px !important;
  padding-bottom: 8px !important; }

/* ---------- Tarjeta base ---------- */
.card { background: var(--sup); border: 1px solid var(--regla); border-radius: var(--r); box-shadow: var(--sombra); }

/* ---------- Encabezado ---------- */
.marca { display: flex; align-items: center; gap: 16px; margin-bottom: 12px; }
.marca svg { width: 44px; height: 44px; color: var(--tinta); }
.marca b { display: block; font: 700 28px/1.15 var(--f); letter-spacing: -0.01em; }
.marca span { color: var(--grafito); font-size: 16px; }

/* ---------- Veredicto (mejor día) ---------- */
.v-lbl { display: flex; align-items: center; gap: 10px; margin: 28px 0 4px; font-size: 17px; font-weight: 500; }
.v-lbl .ic { width: 22px; height: 22px; color: var(--grafito); }
.v-fecha { font: 700 48px/1.1 var(--f); letter-spacing: -0.02em; margin-bottom: 16px; }
.banner { display: flex; gap: 16px; align-items: center; padding: 16px 20px; border-radius: var(--r);
  background: var(--t); border: 1px solid var(--regla); border-left: 4px solid var(--c); margin-bottom: 16px; }
.banner > .ic { width: 32px; height: 32px; color: var(--c); }
.banner b { display: block; color: var(--c); font-size: 20px; font-weight: 700; line-height: 1.3; }
.banner span { display: block; font-size: 16px; line-height: 1.45; }

.lect { display: grid; grid-template-columns: 1.45fr repeat(5, 1fr); padding: 20px 8px; margin-bottom: 16px; }
.lect.n4 { grid-template-columns: 1.45fr repeat(4, 1fr); }
.lect > div { padding: 0 16px; text-align: center; }
.lect > div + div { border-left: 1px solid var(--regla); }
.lect .temp { display: flex; align-items: center; gap: 16px; text-align: left; }
.lect .temp > .ic { width: 52px; height: 52px; color: var(--grafito); }
.lect .temp .big { font: 700 34px/1.1 var(--f); font-variant-numeric: tabular-nums; white-space: nowrap; }
.lect .temp .big small { font-size: 18px; font-weight: 500; color: var(--grafito); }
.lect .ico .ic { width: 24px; height: 24px; color: var(--grafito); }
.lect .k { font-size: 14px; color: var(--grafito); margin: 6px 0 4px; }
.lect .v { display: flex; justify-content: center; align-items: center; gap: 4px; font: 700 22px/1.2 var(--f);
  font-variant-numeric: tabular-nums; white-space: nowrap; }
.lect .v small { font-size: 15px; font-weight: 500; color: var(--grafito); }
.lect .s { font-size: 14px; color: var(--grafito); line-height: 1.35; margin-top: 4px; }

.ojo { display: flex; gap: 16px; align-items: flex-start; padding: 16px 20px; border-radius: var(--r);
  background: var(--acento-suave); border: 1px solid #D4E6EE; font-size: 15px; line-height: 1.55; margin-bottom: 16px; }
.ojo > .ic { width: 24px; height: 24px; color: var(--acento); margin-top: 1px; }
.ojo.neutro { background: var(--sup); border-color: var(--regla); }
.ojo.neutro > .ic { color: var(--verde); }

/* ---------- Ficha de la ruta ---------- */
.ficha { display: grid; grid-template-columns: repeat(6, 1fr); padding: 16px 4px; margin-bottom: 12px; }
.ficha > div { padding: 0 16px; min-width: 0; }
.ficha b { overflow-wrap: anywhere; }
.ficha > div + div { border-left: 1px solid var(--regla); }
.ficha .k { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; font-size: 14px; color: var(--grafito); }
.ficha .k .ic { width: 20px; height: 20px; }
.ficha b { display: block; margin-top: 6px; font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
.nota-ruta { display: flex; gap: 12px; align-items: center; padding: 12px 20px; border-radius: var(--r);
  background: var(--panel); color: var(--grafito); font-size: 15px; margin-bottom: 16px; }
.nota-ruta .ic { width: 20px; height: 20px; }

/* ---------- Notas (aviso de temporada, sin conexión, plan B) ---------- */
.nota { display: flex; gap: 12px; align-items: flex-start; padding: 14px 20px; margin: 0 0 16px;
  background: var(--t, #fff); border: 1px solid var(--regla); border-left: 4px solid var(--c); border-radius: var(--r);
  font-size: 15px; line-height: 1.55; }
.nota-ic .ic { width: 20px; height: 20px; margin-top: 2px; }

/* ---------- Próximos días: una tarjeta por día ---------- */
.sec-h { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  margin: 40px 0 16px; }
.sec-h h3 { display: flex; align-items: center; gap: 12px; margin: 0; padding: 0; font: 700 26px/1.2 var(--f); }
.sec-h h3 .ic { width: 32px; height: 32px; color: var(--grafito); }
.pill { display: inline-flex; align-items: center; gap: 8px; padding: 8px 16px; border-radius: 999px;
  background: var(--sup); border: 1px solid var(--regla); color: var(--grafito); font-size: 14px; }
.dias { display: flex; flex-direction: column; gap: 12px; }
.dcard { display: grid; grid-template-columns: minmax(0, 430px) minmax(0, 1fr); gap: 16px 24px; align-items: center;
  padding: 16px 20px; transition: transform .15s ease, box-shadow .15s ease; }
.dcard:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(23, 34, 44, .07); }
.dcard.mejor { border-left: 4px solid var(--acento); background: #F5FAFC; padding-left: 17px; }
.d-head { display: grid; grid-template-columns: 36px 112px minmax(0, 1fr); grid-template-areas: "c d e" "c d w";
  gap: 8px 16px; align-items: center; }
.d-cielo { grid-area: c; }
.d-dia { grid-area: d; }
.d-estado { grid-area: e; }
.d-ventana { grid-area: w; }
.d-cielo .ic { width: 34px; height: 34px; color: var(--grafito); }
.d-dia b { display: block; font-size: 18px; font-weight: 700; }
.d-dia span { display: block; font-size: 14px; color: var(--grafito); }
.tag-mejor { display: inline-block !important; margin-top: 4px; padding: 2px 10px; border-radius: 999px;
  background: var(--acento-suave); color: var(--acento) !important; font-size: 13px !important; font-weight: 600; }
.badge { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px;
  font-size: 14px; font-weight: 600; white-space: nowrap; }
.badge .ic { width: 16px; height: 16px; }
.d-estado { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; }
.d-estado .s { font-size: 14px; color: var(--grafito); }
.d-ventana { font-size: 15px; line-height: 1.45; color: var(--tinta); }
.d-datos { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr) minmax(0, 1fr) minmax(0, 1fr); }
.d-datos.d3 { grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr) minmax(0, 1fr); }
.dato { padding: 0 14px; border-left: 1px solid var(--regla); }
.dato .val { display: flex; align-items: center; gap: 6px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.dato .val .ic { width: 18px; height: 18px; color: var(--grafito); }
.dato .val b { font-size: 17px; font-weight: 700; }
.dato .val small { font-size: 14px; color: var(--grafito); }
.dato .s { display: block; margin-top: 2px; font-size: 14px; color: var(--grafito); line-height: 1.35;
  overflow-wrap: normal; word-break: normal; hyphens: none; }
.d-avisos { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 6px 24px; padding-top: 12px;
  border-top: 1px dashed var(--regla); font-size: 14px; }
.d-avisos span, .franja .a { display: inline-flex; gap: 8px; align-items: flex-start; }
.d-avisos .ic, .franja .a .ic { width: 18px; height: 18px; color: var(--ocre); margin-top: 1px; }
.franja { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 8px 32px; margin-top: 12px;
  padding: 14px 20px; border-radius: var(--r); background: var(--panel); font-size: 14px; line-height: 1.45; }
.franja .t { width: 100%; font-weight: 700; }
.franja .d { color: var(--grafito); }
.leyenda { color: var(--grafito); font-size: 14px; margin-top: 12px; max-width: 90ch; line-height: 1.55; }
.offline { margin: 8px 0 0; color: var(--grafito); font-size: 14px; max-width: 90ch; }

/* ---------- Tabla por altitud (pestaña) ---------- */
.texto-guia { color: var(--grafito); font-size: 15px; max-width: 80ch; margin-bottom: 16px; }
.tabla { overflow-x: auto; -webkit-overflow-scrolling: touch; border: 1px solid var(--regla); border-radius: var(--r);
  background: var(--sup); box-shadow: var(--sombra); }
.tabla table { border-collapse: collapse; width: 100%; min-width: 640px; font-size: 14px; }
.tabla th { text-align: left; font-weight: 600; font-size: 14px; color: var(--grafito); padding: 12px;
  border-bottom: 1px solid var(--regla); background: var(--sup); }
.tabla th .s { display: block; font-weight: 400; }
.tabla td { padding: 12px; border-bottom: 1px solid var(--regla); vertical-align: top; line-height: 1.35; min-width: 128px; }
.tabla tr:last-child td { border-bottom: 0; }
.tabla td.n { font-variant-numeric: tabular-nums; }
.tabla .p { display: block; font-weight: 700; font-size: 17px; color: var(--tinta); white-space: nowrap; }
.tabla .s { display: block; color: var(--grafito); font-size: 14px; margin-top: 2px; }
.tabla .viento { display: inline-flex; gap: 4px; align-items: center; font-size: 14px; color: var(--grafito); margin-top: 2px; }
.tabla th:first-child, .tabla td:first-child { position: sticky; left: 0; z-index: 1; background: var(--sup);
  box-shadow: 1px 0 0 var(--regla); min-width: 132px; }
.sol { font-size: 15px; color: var(--grafito); margin-top: 16px; }
.pie { color: var(--grafito); font-size: 14px; margin-top: 48px; padding-top: 16px; border-top: 1px solid var(--regla); }
.pie a { color: var(--grafito); }
.pista-movil { display: none; color: var(--grafito); font-size: 14px; margin-top: 8px; }

/* ---------- Tablet (≤ 1180 px): la tarjeta de día apila cabecera y datos ---------- */
@media (max-width: 1180px) {
  .dcard { grid-template-columns: 1fr; }
  .d-datos { padding-top: 14px; border-top: 1px solid var(--regla); }
  .dato:first-child { border-left: 0; padding-left: 0; }
  .lect.lect.lect { grid-template-columns: repeat(3, 1fr); row-gap: 20px; }
  .lect .temp { grid-column: 1 / -1; justify-content: center; padding-bottom: 16px; border-bottom: 1px solid var(--regla); }
  .lect > div + div { border-left: 0; }
  .lect > div:nth-child(3n+3), .lect > div:nth-child(3n+4) { border-left: 1px solid var(--regla); }
  .ficha { grid-template-columns: repeat(3, 1fr); row-gap: 16px; }
  .ficha > div:nth-child(4) { border-left: 0; }
}

/* ---------- Móvil (≤ 640 px) ---------- */
@media (max-width: 640px) {
  .block-container { padding-left: 16px; padding-right: 16px; padding-top: 2.5rem; }
  .marca svg { width: 36px; height: 36px; }
  .marca b { font-size: 22px; }
  .marca span { font-size: 14px; }
  .v-lbl { margin-top: 20px; font-size: 15px; }
  .v-fecha { font-size: 34px; margin-bottom: 12px; }
  .banner { padding: 14px 16px; gap: 12px; }
  .banner > .ic { width: 26px; height: 26px; }
  .banner b { font-size: 18px; }
  .banner span { font-size: 15px; }
  .lect.lect.lect { grid-template-columns: repeat(2, 1fr); padding: 16px 0; }
  .lect > div { padding: 0 12px; }
  .lect .temp .big { font-size: 30px; }
  .lect .v { font-size: 20px; }
  .lect > div:nth-child(n) { border-left: 0; }
  .lect > div:nth-child(2n+3) { border-left: 1px solid var(--regla); }
  .ficha { grid-template-columns: repeat(2, 1fr); }
  .ficha > div:nth-child(n) { border-left: 0; }
  .ficha > div:nth-child(2n) { border-left: 1px solid var(--regla); }
  .sec-h h3 { font-size: 22px; }
  .badge { white-space: normal; }
  .ficha > div { padding: 0 12px; }
  .dcard, .dcard.mejor { padding: 14px 16px; }
  .dcard.mejor { padding-left: 13px; }
  .d-head { grid-template-columns: 32px minmax(0, 1fr); grid-template-areas: "c d" "c e" "w w"; gap: 8px 12px; }
  .d-cielo { align-self: start; }
  .d-datos.d-datos.d-datos { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 14px; }
  .dato:nth-child(n) { border-left: 0; padding-left: 0; }
  .dato:nth-child(2n) { border-left: 1px solid var(--regla); padding-left: 14px; }
  .pista-movil { display: block; }
  /* Pestañas como 2×2 botones segmentados: las cuatro visibles, sin scroll oculto ni textos montados */
  .stTabs [role="tablist"] { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px;
    overflow: visible; }
  .stTabs [data-testid="stTab"] { min-height: 48px; padding: 8px 12px; border: 1px solid var(--regla);
    border-radius: var(--r-ctl); background: var(--sup); }
  .stTabs [data-testid="stTab"][aria-selected="true"] { background: var(--acento-suave); border-color: var(--acento); }
  .stTabs [data-testid="stTab"][aria-selected="true"] p { color: var(--acento); }
  .stTabs [data-testid="stTab"] p { font-size: 15px; white-space: normal; text-align: center; line-height: 1.25; }
  .stTabs .react-aria-SelectionIndicator { display: none; }
  /* La barra flotante de Streamlit (pantalla completa) tapa títulos en pantallas angostas */
  [data-testid="stElementToolbar"] { display: none !important; }
  .stApp [data-testid="stMarkdownContainer"] h4.graf-t { font-size: 15px !important; }
}
@media (prefers-reduced-motion: reduce) {
  .dcard, .dcard:hover { transition: none; transform: none; }
}
</style>
""".replace("{{PIN}}", _svg_uri("map-pin")).replace("{{SLIDERS}}", _svg_uri("sliders"))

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
