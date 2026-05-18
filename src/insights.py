"""
insights.py — Retail Intelligence: Motor de Insights con LLM
=============================================================
Lee metrics.json y genera insights.json con insights accionables.
Implementa y compara dos estrategias de prompting:
  - Estrategia A: zero-shot
  - Estrategia B: few-shot

Usa la API de Anthropic (Claude) como backend LLM.
Requiere la variable de entorno ANTHROPIC_API_KEY o pasarla con --api-key.

Uso:
    python insights.py --input output/metrics.json --output output/insights.json
    python insights.py --input output/metrics.json --output output/insights.json --estrategia B
    python insights.py --input output/metrics.json --output output/insights.json --comparar

Autor: Proyecto Universitario Retail Intelligence
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict

from groq import Groq

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

# Cambia a "pt" para generar los insights en portugués
IDIOMA = "es"

# Modelo de Groq — llama-3.3-70b-versatile es el más capaz del plan gratuito
MODELO = "llama-3.3-70b-versatile"
TEMPERATURE = 0  # Reproducibilidad garantizada

# API key — se lee desde ApiKey.txt en la carpeta del script o en la raíz del proyecto
def cargar_api_key() -> str:
    """Lee la API key desde ApiKey.txt (ignorado en .gitignore por seguridad)."""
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
                print(f"⚠️  Error leyendo {api_key_file}: {e}")
                break

    # Fallback a variable de entorno
    return os.environ.get("GROQ_API_KEY", "")

GROQ_API_KEY = cargar_api_key()

# Carpeta de prompts — relativa al proyecto raíz
PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

TEXTOS = {
    "es": {
        "idioma_instruccion": "Responde siempre en español.",
        "categorias": "trafico, zona, funil, anomalia, demografico",
        "urgencias": "inmediata, esta_semana, proximo_mes",
        "titulo_zero": "ANÁLISIS DE DATOS DE TIENDA RETAIL",
        "titulo_few": "ANÁLISIS DE DATOS DE TIENDA RETAIL (CON EJEMPLOS)",
        "log_generando": "Generando insights con estrategia",
        "log_ollama_error": "Error conectando con Ollama",
        "log_parse_error": "Error parseando JSON del LLM — guardando respuesta cruda",
        "resumen_ejecutivo": "resumen_ejecutivo",
    },
    "pt": {
        "idioma_instruccion": "Responde sempre em português.",
        "categorias": "trafego, zona, funil, anomalia, demografico",
        "urgencias": "imediata, esta_semana, proximo_mes",
        "titulo_zero": "ANÁLISE DE DADOS DE LOJA RETAIL",
        "titulo_few": "ANÁLISE DE DADOS DE LOJA RETAIL (COM EXEMPLOS)",
        "log_generando": "Gerando insights com estratégia",
        "log_ollama_error": "Erro ao conectar com Ollama",
        "log_parse_error": "Erro ao parsear JSON do LLM — guardando resposta crua",
        "resumen_ejecutivo": "resumo_executivo",
    },
}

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
# CARGA DE MÉTRICAS
# ─────────────────────────────────────────────────────────────────────────────

def cargar_metricas(ruta: Path) -> Dict[str, Any]:
    log.info(f"Cargando métricas desde {ruta} …")
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)


def resumir_metricas(metricas: Dict[str, Any]) -> str:
    """
    Extrae un subconjunto compacto de métricas para el prompt.
    Evita saturar el contexto del LLM con datos irrelevantes.
    Solo incluye lo más accionable.
    """
    trafico = metricas.get("trafico", {})
    funil = metricas.get("funil", {})
    anomalias = metricas.get("anomalias", {})
    zonas = metricas.get("zonas", {})
    demo = metricas.get("demograficos", {})
    calidad = metricas.get("calidad_reconstruccion", {})

    resumen = {
        "periodo": metricas.get("meta", {}).get("rango_fechas", {}),
        "trafico": {
            "total_visitantes_semana": trafico.get("total_visitantes_semana"),
            "media_visitantes_dia": trafico.get("media_visitantes_dia"),
            "dia_mas_concurrido": trafico.get("dia_mas_concurrido"),
            "dia_menos_concurrido": trafico.get("dia_menos_concurrido"),
            "hora_pico": trafico.get("hora_pico"),
            "hora_valle": trafico.get("hora_valle"),
            "duracion_media_visita_min": trafico.get("duracion_media_visita_min"),
            "visitantes_por_dia": trafico.get("visitantes_por_dia", []),
        },
        "funil": {
            "total_entraron": funil.get("total_entraron"),
            "total_llegaron_caja": funil.get("total_llegaron_caja"),
            "pct_conversion": funil.get("pct_conversion"),
            "total_sin_caja": funil.get("total_sin_caja"),
            "top5_zonas_dropoff": funil.get("top5_zonas_dropoff", []),
            "funil_por_caja": funil.get("funil_por_caja", []),
        },
        "zonas_top5_trafico": zonas.get("por_zona", [])[:5],
        "zonas_top5_dwell": sorted(
            zonas.get("por_zona", []),
            key=lambda x: x.get("dwell_medio_s", 0),
            reverse=True
        )[:5],
        "top10_secuencias": zonas.get("top10_secuencias", []),
        "anomalias": {
            "dia_evaluacion": anomalias.get("dia_evaluacion"),
            "n_anomalias_trafico": anomalias.get("n_anomalias_trafico"),
            "n_anomalias_dwell": anomalias.get("n_anomalias_dwell"),
            "top_anomalias": sorted(
                anomalias.get("anomalias_trafico", []),
                key=lambda x: abs(x.get("desviacion_sigma", 0)),
                reverse=True
            )[:5],
        },
        "demograficos": {
            "distribucion_global": demo.get("distribucion_global", {}),
            "dwell_por_genero": demo.get("dwell_por_genero", []),
            "dwell_por_edad": demo.get("dwell_por_edad", []),
        },
        "calidad_reconstruccion": calidad,
    }
    return json.dumps(resumen, ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA DE OUTPUT (compartido por ambas estrategias)
# ─────────────────────────────────────────────────────────────────────────────

def _schema_output(t: Dict) -> str:
    return f"""
Devuelve ÚNICAMENTE un objeto JSON válido con esta estructura exacta, sin texto adicional, sin explicaciones, sin bloques de código markdown:

{{
  "insights": [
    {{
      "id": "INS_001",
      "categoria": "{t['categorias']}",
      "titulo": "frase corta que resume el insight",
      "observacion": "qué muestran los datos: hechos y números concretos",
      "implicacion": "qué significa esto operacionalmente",
      "recomendacion": "acción concreta que el gestor puede tomar",
      "urgencia": "{t['urgencias']}",
      "confianza": 0.0
    }}
  ],
  "{t['resumen_ejecutivo']}": "3 bullets con los insights más importantes"
}}

Genera entre 8 y 12 insights. Prioriza los más accionables.
{t['idioma_instruccion']}
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE PROMPTS DESDE ARCHIVO
# ─────────────────────────────────────────────────────────────────────────────

def cargar_prompt(nombre_archivo: str) -> str:
    """
    Carga el contenido de un archivo .txt desde la carpeta prompts/.
    Si el archivo no existe, lanza un error claro indicando la ruta esperada.
    """
    ruta = PROMPTS_DIR / nombre_archivo
    if not ruta.exists():
        raise FileNotFoundError(
            f"Prompt no encontrado: {ruta}\n"
            f"Asegúrate de que la carpeta 'prompts/' existe junto a insights.py "
            f"y contiene '{nombre_archivo}'."
        )
    return ruta.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# ESTRATEGIA A — ZERO-SHOT
# ─────────────────────────────────────────────────────────────────────────────

def prompt_zero_shot(datos_resumidos: str, t: Dict) -> str:
    """
    Carga el prompt desde prompts/zero_shot_A.txt e inyecta los datos.
    El placeholder {datos_resumidos} en el .txt es reemplazado por las métricas reales.
    """
    plantilla = cargar_prompt("zero_shot_A.txt")
    return plantilla.replace("{datos_resumidos}", datos_resumidos)


# ─────────────────────────────────────────────────────────────────────────────
# ESTRATEGIA B — FEW-SHOT
# ─────────────────────────────────────────────────────────────────────────────

def prompt_few_shot(datos_resumidos: str, t: Dict) -> str:
    """
    Carga el prompt desde prompts/few_shot_B.txt e inyecta los datos.
    El placeholder {datos_resumidos} en el .txt es reemplazado por las métricas reales.
    """
    plantilla = cargar_prompt("few_shot_B.txt")
    return plantilla.replace("{datos_resumidos}", datos_resumidos)


# ─────────────────────────────────────────────────────────────────────────────
# LLAMADA A LA API DE GROQ
# ─────────────────────────────────────────────────────────────────────────────

def llamar_groq(prompt: str) -> str:
    """
    Llama a la API de Groq y devuelve el texto generado.
    temperature=0 para reproducibilidad garantizada.
    """
    api_key = GROQ_API_KEY
    if not api_key:
        raise RuntimeError(
            "No se encontró GROQ_API_KEY.\n"
            "Opciones:\n"
            "  1. Variable de entorno: set GROQ_API_KEY=gsk_...\n"
            "  2. Argumento:           python insights.py --api-key gsk_..."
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


def parsear_respuesta(texto: str) -> Dict[str, Any]:
    """
    Extrae el JSON de la respuesta del LLM.
    El LLM a veces añade texto antes/después del JSON — lo filtramos.
    """
    # Intentar parseo directo
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        pass

    # Buscar el primer { ... } válido
    inicio = texto.find("{")
    fin = texto.rfind("}") + 1
    if inicio != -1 and fin > inicio:
        try:
            return json.loads(texto[inicio:fin])
        except json.JSONDecodeError:
            pass

    # Si falla todo, devolver respuesta cruda para debugging
    log.warning(TEXTOS[IDIOMA]["log_parse_error"])
    return {"error": "parse_fallido", "respuesta_cruda": texto}


# ─────────────────────────────────────────────────────────────────────────────
# COMPARACIÓN DE ESTRATEGIAS
# ─────────────────────────────────────────────────────────────────────────────

def evaluar_calidad_insight(insight: Dict) -> Dict[str, Any]:
    """
    Heurísticas automáticas para puntuar un insight:
    - ¿Tiene números en la observación?
    - ¿La recomendación tiene más de 10 palabras?
    - ¿La confianza está definida y es > 0?
    - ¿Los campos obligatorios están presentes?
    """
    import re
    campos_ok = all(
        k in insight and insight[k]
        for k in ["titulo", "observacion", "implicacion", "recomendacion", "urgencia"]
    )
    tiene_numeros = bool(re.search(r"\d+", insight.get("observacion", "")))
    recomendacion_larga = len(insight.get("recomendacion", "").split()) >= 10
    confianza_ok = isinstance(insight.get("confianza"), (int, float)) and insight.get("confianza", 0) > 0

    score = sum([campos_ok, tiene_numeros, recomendacion_larga, confianza_ok]) / 4

    return {
        "campos_completos": campos_ok,
        "tiene_numeros": tiene_numeros,
        "recomendacion_detallada": recomendacion_larga,
        "confianza_definida": confianza_ok,
        "score_calidad": round(score, 2),
    }


def comparar_estrategias(resultado_a: Dict, resultado_b: Dict) -> Dict[str, Any]:
    """
    Compara cuantitativamente los resultados de las estrategias A y B.
    """
    def analizar(resultado: Dict) -> Dict:
        insights = resultado.get("insights", [])
        if not insights:
            return {"n_insights": 0, "score_medio": 0.0, "evaluaciones": []}
        evaluaciones = [evaluar_calidad_insight(i) for i in insights]
        score_medio = sum(e["score_calidad"] for e in evaluaciones) / len(evaluaciones)
        return {
            "n_insights": len(insights),
            "score_medio_calidad": round(score_medio, 3),
            "pct_con_numeros": round(100 * sum(e["tiene_numeros"] for e in evaluaciones) / len(evaluaciones), 1),
            "pct_recomendacion_detallada": round(100 * sum(e["recomendacion_detallada"] for e in evaluaciones) / len(evaluaciones), 1),
            "pct_confianza_definida": round(100 * sum(e["confianza_definida"] for e in evaluaciones) / len(evaluaciones), 1),
            "evaluaciones_por_insight": evaluaciones,
        }

    stats_a = analizar(resultado_a)
    stats_b = analizar(resultado_b)
    ganador = "B (few-shot)" if stats_b["score_medio_calidad"] >= stats_a["score_medio_calidad"] else "A (zero-shot)"

    return {
        "estrategia_A_zero_shot": stats_a,
        "estrategia_B_few_shot": stats_b,
        "ganador": ganador,
        "diferencia_score": round(
            stats_b["score_medio_calidad"] - stats_a["score_medio_calidad"], 3
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def generar_insights(
    metricas: Dict[str, Any],
    estrategia: str,
) -> Dict[str, Any]:
    """
    Genera insights con la estrategia indicada ('A' o 'B').
    Devuelve el JSON parseado del LLM + metadatos.
    """
    t = TEXTOS[IDIOMA]
    datos = resumir_metricas(metricas)
    log.info(f"{t['log_generando']} {estrategia} …")

    if estrategia == "A":
        prompt = prompt_zero_shot(datos, t)
    else:
        prompt = prompt_few_shot(datos, t)

    t0 = time.perf_counter()
    respuesta_cruda = llamar_groq(prompt)
    elapsed = time.perf_counter() - t0

    resultado = parsear_respuesta(respuesta_cruda)
    resultado["_meta"] = {
        "estrategia": estrategia,
        "modelo": MODELO,
        "idioma": IDIOMA,
        "tiempo_generacion_s": round(elapsed, 1),
        "tokens_prompt_aprox": len(prompt.split()),
    }
    return resultado


def ejecutar(
    ruta_entrada: Path,
    ruta_salida: Path,
    estrategia: str,
    comparar: bool,
) -> None:
    t_total = time.perf_counter()

    metricas = cargar_metricas(ruta_entrada)

    if comparar:
        # Ejecutar ambas estrategias y comparar
        log.info("Modo comparación: ejecutando estrategias A y B …")
        resultado_a = generar_insights(metricas, "A")
        resultado_b = generar_insights(metricas, "B")
        comparacion = comparar_estrategias(resultado_a, resultado_b)

        output = {
            "modo": "comparacion",
            "resultado_A": resultado_a,
            "resultado_B": resultado_b,
            "comparacion": comparacion,
        }

        # Mostrar resumen de comparación
        sep = "─" * 56
        print(f"\n{sep}")
        print("  COMPARACIÓN DE ESTRATEGIAS")
        print(sep)
        print(f"  Estrategia A (zero-shot):")
        print(f"    Insights generados  : {comparacion['estrategia_A_zero_shot']['n_insights']}")
        print(f"    Score medio calidad : {comparacion['estrategia_A_zero_shot']['score_medio_calidad']:.3f}")
        print(f"    % con números       : {comparacion['estrategia_A_zero_shot']['pct_con_numeros']:.1f}%")
        print(f"  Estrategia B (few-shot):")
        print(f"    Insights generados  : {comparacion['estrategia_B_few_shot']['n_insights']}")
        print(f"    Score medio calidad : {comparacion['estrategia_B_few_shot']['score_medio_calidad']:.3f}")
        print(f"    % con números       : {comparacion['estrategia_B_few_shot']['pct_con_numeros']:.1f}%")
        print(f"  Ganador              : {comparacion['ganador']}")
        print(sep)

    else:
        # Ejecutar solo la estrategia indicada
        output = generar_insights(metricas, estrategia)
        n = len(output.get("insights", []))
        log.info(f"Generados {n} insights con estrategia {estrategia}")

    # Guardar output
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - t_total
    log.info(f"insights.json escrito en {ruta_salida} ({elapsed:.1f} s total)")


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    # Usar la carpeta 'output' relativa al proyecto (no al script)
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    default_input = project_dir / "output" / "metrics.json"
    default_output = project_dir / "output" / "insights.json"
    
    parser = argparse.ArgumentParser(
        description="Retail Intelligence — Motor de Insights LLM (insights.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=default_input,
        help="Ruta al metrics.json generado por analytics.py",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=default_output,
        help="Ruta de salida para insights.json",
    )
    parser.add_argument(
        "--estrategia",
        choices=["A", "B"],
        default="B",
        help="Estrategia de prompting: A=zero-shot, B=few-shot",
    )
    parser.add_argument(
        "--comparar",
        action="store_true",
        help="Ejecutar ambas estrategias y comparar cuantitativamente",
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
        help="Modelo Groq a usar (ej: llama-3.3-70b-versatile, llama-4-scout-17b-16e-instruct)",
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

    # API key: argumento tiene prioridad sobre variable de entorno
    global GROQ_API_KEY, MODELO
    if args.api_key:
        GROQ_API_KEY = args.api_key
    MODELO = args.modelo

    ejecutar(args.input, args.output, args.estrategia, args.comparar)


if __name__ == "__main__":
    main()