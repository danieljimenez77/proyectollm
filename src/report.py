"""
report.py — Retail Intelligence: Generador de Informe Semanal
=============================================================
Lee insights.json y genera weekly_report.md — un briefing semanal
en lenguaje natural para el gestor de tienda, sin jerga técnica.

El LLM (Groq) se encarga exclusivamente de la redacción.
Toda la estructura y los datos vienen de insights.json.

Uso:
    python report.py --input output/insights.json --output output/weekly_report.md

Autor: Proyecto Universitario Retail Intelligence
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from groq import Groq

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

IDIOMA = "es"  # Cambia a "pt" para el informe en portugués

MODELO = "llama-3.3-70b-versatile"
TEMPERATURE = 0  # Reproducibilidad garantizada


def cargar_api_key() -> str:
    """Lee la API key desde ApiKey.txt en src/ o en la raíz del proyecto."""
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    candidates = [
        script_dir / "ApiKey.txt",
        project_dir / "ApiKey.txt",
    ]

    for api_key_file in candidates:
        if api_key_file.exists():
            try:
                return api_key_file.read_text(encoding="utf-8").strip()
            except Exception as e:
                log.warning(f"⚠️ Error leyendo {api_key_file}: {e}")
                break

    return os.environ.get("GROQ_API_KEY", "")

GROQ_API_KEY = cargar_api_key()

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────

def cargar_insights(ruta: Path) -> Dict[str, Any]:
    log.info(f"Cargando insights desde {ruta} …")
    with open(ruta, "r", encoding="utf-8") as f:
        datos = json.load(f)

    # Soporta tanto modo normal como modo comparación
    if datos.get("modo") == "comparacion":
        # Usar el resultado de la estrategia ganadora (B por defecto)
        log.info("Modo comparación detectado — usando resultado de estrategia B (few-shot)")
        return datos.get("resultado_B", datos.get("resultado_A", {}))
    return datos


def extraer_insights_lista(datos: Dict[str, Any]) -> List[Dict]:
    """Extrae la lista de insights del JSON, sea cual sea su estructura."""
    insights = datos.get("insights", [])
    if not insights:
        raise ValueError("No se encontraron insights en el JSON de entrada.")
    return insights


def agrupar_por_categoria(insights: List[Dict]) -> Dict[str, List[Dict]]:
    """Agrupa los insights por categoría para estructurar el informe."""
    grupos: Dict[str, List[Dict]] = {}
    for ins in insights:
        cat = ins.get("categoria", "general")
        grupos.setdefault(cat, []).append(ins)
    return grupos


# ─────────────────────────────────────────────────────────────────────────────
# LLAMADA A GROQ
# ─────────────────────────────────────────────────────────────────────────────

def llamar_groq(prompt: str) -> str:
    """Llama a Groq y devuelve el texto generado."""
    api_key = GROQ_API_KEY
    if not api_key:
        raise RuntimeError(
            "No se encontró GROQ_API_KEY.\n"
            "Usa: python report.py --api-key gsk_..."
        )
    try:
        log.info(f"Llamando a Groq ({MODELO}) …")
        t0 = time.perf_counter()
        cliente = Groq(api_key=api_key)
        respuesta = cliente.chat.completions.create(
            model=MODELO,
            temperature=TEMPERATURE,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        elapsed = time.perf_counter() - t0
        log.info(f"Groq respondió en {elapsed:.1f} s")
        return respuesta.choices[0].message.content
    except Exception as e:
        mensaje = str(e)
        if "401" in mensaje or "invalid_api_key" in mensaje.lower():
            raise RuntimeError("API key inválida. Verifica tu clave en console.groq.com")
        if "429" in mensaje or "rate_limit" in mensaje.lower():
            raise RuntimeError("Rate limit alcanzado. Espera unos segundos e intenta de nuevo.")
        raise RuntimeError(f"Error llamando a Groq: {mensaje}")


# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS POR SECCIÓN
# Cada sección del informe se genera con un prompt independiente.
# Esto evita que el LLM pierda contexto en respuestas muy largas.
# ─────────────────────────────────────────────────────────────────────────────

def _idioma_instruccion() -> str:
    return "Escribe en español." if IDIOMA == "es" else "Escreve em português."


def prompt_resumen_ejecutivo(insights: List[Dict], resumen_llm: str) -> str:
    top3 = insights[:3]
    datos = "\n".join(
        f"- {i.get('titulo', '')}: {i.get('observacion', '')}"
        for i in top3
    )
    return f"""Eres un consultor de retail escribiendo un briefing semanal para el gestor de una tienda.
{_idioma_instruccion()}
Redacta un RESUMEN EJECUTIVO de máximo 150 palabras con los 3 hechos más importantes de la semana.
Usa lenguaje directo, números concretos y sin jerga técnica.
No uses títulos ni bullets — es un párrafo continuo que el gestor leerá en 30 segundos.

Resumen del sistema de análisis:
{resumen_llm}

Top 3 insights:
{datos}

Escribe solo el párrafo del resumen ejecutivo, sin introducción ni comentarios adicionales."""


def prompt_seccion_trafico(insights_trafico: List[Dict]) -> str:
    datos = json.dumps(insights_trafico, ensure_ascii=False, indent=2)
    return f"""Eres un consultor de retail escribiendo la sección de tráfico de un informe semanal.
{_idioma_instruccion()}
Redacta la sección "## 2. Performance de Tráfico" en Markdown.
Incluye: afluencia de la semana, patrones de hora pico, días más y menos concurridos.
Usa números concretos. Máximo 200 palabras. Sin jerga técnica.
Termina con 1 observación clave para el gestor.

Datos de tráfico:
{datos}

Escribe solo el contenido de esta sección, empezando por el título ## 2. Performance de Tráfico"""


def prompt_seccion_zonas(insights_zona: List[Dict]) -> str:
    datos = json.dumps(insights_zona, ensure_ascii=False, indent=2)
    return f"""Eres un consultor de retail escribiendo la sección de zonas de un informe semanal.
{_idioma_instruccion()}
Redacta la sección "## 3. Análisis de Zonas" en Markdown.
Menciona las zonas con mejor y peor rendimiento.
Para cada zona problemática: hipótesis de causa y recomendación concreta.
Máximo 250 palabras. Sin jerga técnica.

Datos de zonas:
{datos}

Escribe solo el contenido de esta sección, empezando por el título ## 3. Análisis de Zonas"""


def prompt_seccion_funil(insights_funil: List[Dict]) -> str:
    datos = json.dumps(insights_funil, ensure_ascii=False, indent=2)
    return f"""Eres un consultor de retail escribiendo la sección de funil de clientes de un informe semanal.
{_idioma_instruccion()}
Redacta la sección "## 4. Funil de Clientes" en Markdown.
Explica: de cuántos entraron, cuántos llegaron a caja, dónde se pierde el tráfico,
y cuál es el perfil de los clientes que no compran.
Máximo 200 palabras. Sin jerga técnica.

Datos del funil:
{datos}

Escribe solo el contenido de esta sección, empezando por el título ## 4. Funil de Clientes"""


def prompt_seccion_anomalias(insights_anomalia: List[Dict]) -> str:
    datos = json.dumps(insights_anomalia, ensure_ascii=False, indent=2)
    return f"""Eres un consultor de retail escribiendo la sección de anomalías de un informe semanal.
{_idioma_instruccion()}
Redacta la sección "## 5. Anomalías de la Semana" en Markdown.
Para cada anomalía: descripción clara, magnitud del desvío, posible causa y acción recomendada.
Si no hay anomalías, indícalo brevemente.
Máximo 250 palabras. Sin jerga técnica — di "zona de cajas" en vez de "Z_C1".

Datos de anomalías:
{datos}

Escribe solo el contenido de esta sección, empezando por el título ## 5. Anomalías de la Semana"""


def prompt_seccion_recomendaciones(todos_insights: List[Dict]) -> str:
    # Filtrar los de mayor urgencia primero
    ordenados = sorted(
        todos_insights,
        key=lambda x: {"inmediata": 0, "esta_semana": 1, "proximo_mes": 2}.get(
            x.get("urgencia", "proximo_mes"), 2
        ),
    )
    top5 = ordenados[:5]
    datos = json.dumps(top5, ensure_ascii=False, indent=2)
    return f"""Eres un consultor de retail escribiendo las recomendaciones de un informe semanal.
{_idioma_instruccion()}
Redacta la sección "## 6. Recomendaciones para la Próxima Semana" en Markdown.
Lista exactamente 5 acciones concretas, ordenadas por urgencia (más urgente primero).
Cada acción debe ser tan específica que pueda ejecutarse sin interpretación adicional.
Formato: lista numerada. Incluye para cada una: qué hacer, dónde, cuándo.
Sin jerga técnica.

Insights más urgentes:
{datos}

Escribe solo el contenido de esta sección, empezando por el título ## 6. Recomendaciones para la Próxima Semana"""


# ─────────────────────────────────────────────────────────────────────────────
# CABECERA DEL INFORME (generada en Python, sin LLM)
# ─────────────────────────────────────────────────────────────────────────────

def generar_cabecera(datos: Dict[str, Any]) -> str:
    """
    La cabecera se genera directamente en Python con los metadatos.
    No necesita LLM — es información estructurada.
    """
    meta = datos.get("_meta", {})
    modelo_usado = meta.get("modelo", MODELO)
    estrategia = meta.get("estrategia", "B")
    n_insights = len(datos.get("insights", []))
    now = time.strftime("%d/%m/%Y %H:%M")

    return f"""# 📊 Informe Semanal de Inteligencia Retail

> **Generado automáticamente** | {now}
> Modelo: `{modelo_usado}` | Estrategia de prompting: `{"Few-shot" if estrategia == "B" else "Zero-shot"}`
> Insights analizados: **{n_insights}**

---

"""


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE DE GENERACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def generar_informe(datos: Dict[str, Any]) -> str:
    """
    Genera el informe completo sección por sección.
    Cada sección tiene su propio prompt para mantener calidad y contexto.
    """
    insights = extraer_insights_lista(datos)
    grupos = agrupar_por_categoria(insights)
    resumen_llm = datos.get("resumen_ejecutivo", datos.get("resumo_executivo", ""))

    secciones = []

    # ── Cabecera (Python puro) ────────────────────────────────────────────────
    log.info("Generando cabecera …")
    secciones.append(generar_cabecera(datos))

    # ── 1. Resumen ejecutivo ──────────────────────────────────────────────────
    log.info("Generando sección 1: Resumen ejecutivo …")
    texto = llamar_groq(prompt_resumen_ejecutivo(insights, resumen_llm))
    secciones.append(f"## 1. Resumen Ejecutivo\n\n{texto.strip()}\n\n---\n\n")

    # ── 2. Tráfico ───────────────────────────────────────────────────────────
    log.info("Generando sección 2: Tráfico …")
    insights_trafico = grupos.get("trafico", grupos.get("trafego", insights[:2]))
    texto = llamar_groq(prompt_seccion_trafico(insights_trafico))
    secciones.append(f"{texto.strip()}\n\n---\n\n")

    # ── 3. Zonas ─────────────────────────────────────────────────────────────
    log.info("Generando sección 3: Zonas …")
    insights_zona = grupos.get("zona", insights[:2])
    texto = llamar_groq(prompt_seccion_zonas(insights_zona))
    secciones.append(f"{texto.strip()}\n\n---\n\n")

    # ── 4. Funil ─────────────────────────────────────────────────────────────
    log.info("Generando sección 4: Funil …")
    insights_funil = grupos.get("funil", [])
    if not insights_funil:
        insights_funil = [i for i in insights if "caja" in i.get("observacion", "").lower()]
    if not insights_funil:
        insights_funil = insights[:1]
    texto = llamar_groq(prompt_seccion_funil(insights_funil))
    secciones.append(f"{texto.strip()}\n\n---\n\n")

    # ── 5. Anomalías ─────────────────────────────────────────────────────────
    log.info("Generando sección 5: Anomalías …")
    insights_anomalia = grupos.get("anomalia", [])
    texto = llamar_groq(prompt_seccion_anomalias(insights_anomalia))
    secciones.append(f"{texto.strip()}\n\n---\n\n")

    # ── 6. Recomendaciones ────────────────────────────────────────────────────
    log.info("Generando sección 6: Recomendaciones …")
    texto = llamar_groq(prompt_seccion_recomendaciones(insights))
    secciones.append(f"{texto.strip()}\n\n---\n\n")

    # ── Pie de página (Python puro) ───────────────────────────────────────────
    secciones.append(
        "_Informe generado automáticamente por el pipeline de Retail Intelligence. "
        "Los datos provienen de eventos anónimos de visión computacional procesados "
        "mediante reconstrucción heurística de trayectorias._\n"
    )

    return "".join(secciones)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar(ruta_entrada: Path, ruta_salida: Path) -> None:
    t_inicio = time.perf_counter()

    # 1. Cargar insights
    datos = cargar_insights(ruta_entrada)
    n_insights = len(datos.get("insights", []))
    log.info(f"{n_insights} insights cargados")

    # 2. Generar informe sección por sección
    informe = generar_informe(datos)

    # 3. Guardar Markdown
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        f.write(informe)

    elapsed = time.perf_counter() - t_inicio

    sep = "─" * 56
    print(f"\n{sep}")
    print("  REPORT — RESUMEN DE EJECUCIÓN")
    print(sep)
    print(f"  Insights procesados      : {n_insights:>10}")
    print(f"  Secciones generadas      : {'6':>10}")
    print(f"  Output                   : {ruta_salida}")
    print(f"  Tiempo total             : {elapsed:>9.1f} s")
    print(sep)

    log.info(f"weekly_report.md escrito en {ruta_salida}")


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    default_input = project_dir / "output" / "insights.json"
    default_output = project_dir / "output" / "weekly_report.md"

    parser = argparse.ArgumentParser(
        description="Retail Intelligence — Generador de Informe Semanal (report.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=default_input,
        help="Ruta al insights.json generado por insights.py",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=default_output,
        help="Ruta de salida para el informe semanal en Markdown",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="Groq API key (alternativa a la variable de entorno GROQ_API_KEY)",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default=MODELO,
        help="Modelo Groq a usar",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Activar logging a nivel DEBUG",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    global GROQ_API_KEY, MODELO
    if args.api_key:
        GROQ_API_KEY = args.api_key
    MODELO = args.modelo

    ejecutar(args.input, args.output)


if __name__ == "__main__":
    main()