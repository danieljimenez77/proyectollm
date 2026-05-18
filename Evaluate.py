"""
evaluate.py — Retail Intelligence: Harness de Evaluación
=========================================================
Evalúa el pipeline completo de punta a punta sobre un dataset

"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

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
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

# Directorios temporales para el pipeline de evaluación
EVAL_DIR = Path("eval_tmp")
EVAL_JOURNEYS = EVAL_DIR / "journeys_eval.csv"
EVAL_METRICS = EVAL_DIR / "metrics_eval.json"
EVAL_INSIGHTS = EVAL_DIR / "insights_eval.json"

# Rutas a los módulos del pipeline
STITCHER = Path("stitcher.py")
ANALYTICS = Path("analytics.py")
INSIGHTS = Path("insights.py")

# Zonas del sistema
ZONAS_ENTRADA = {"Z_E1", "Z_E2"}
ZONAS_CAJA = {"Z_C1", "Z_C2", "Z_C3", "Z_CK"}
ZONAS_SALIDA = ZONAS_ENTRADA | {"Z_CK"}


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1: EJECUTAR EL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar_comando(cmd: List[str], descripcion: str) -> Tuple[bool, float, str]:
    """
    Ejecuta un comando del pipeline y devuelve (éxito, tiempo, mensaje_error).
    """
    log.info(f"Ejecutando: {descripcion} …")
    t0 = time.perf_counter()
    try:
        resultado = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10 minutos máximo por módulo
        )
        elapsed = time.perf_counter() - t0
        if resultado.returncode != 0:
            return False, elapsed, resultado.stderr[-1000:]  # últimas 1000 chars del error
        return True, elapsed, ""
    except subprocess.TimeoutExpired:
        return False, 600.0, f"Timeout: {descripcion} tardó más de 10 minutos"
    except Exception as e:
        return False, 0.0, str(e)


def ejecutar_pipeline(
    data_path: Path,
    api_key: str,
    groq_modelo: str,
) -> Dict[str, Any]:
    """
    Ejecuta los 3 primeros módulos del pipeline sobre el dataset de validación.
    Devuelve un dict con los resultados de cada paso.
    """
    EVAL_DIR.mkdir(exist_ok=True)
    python = sys.executable
    resultados = {}

    # ── Paso 1: stitcher.py ───────────────────────────────────────────────────
    ok, t, err = ejecutar_comando(
        [python, str(STITCHER), "--input", str(data_path), "--output", str(EVAL_JOURNEYS)],
        "stitcher.py"
    )
    resultados["stitcher"] = {"ok": ok, "tiempo_s": round(t, 1), "error": err}
    if not ok:
        log.error(f"stitcher.py falló: {err}")
        return resultados

    # ── Paso 2: analytics.py ─────────────────────────────────────────────────
    ok, t, err = ejecutar_comando(
        [python, str(ANALYTICS), "--input", str(EVAL_JOURNEYS), "--output", str(EVAL_METRICS)],
        "analytics.py"
    )
    resultados["analytics"] = {"ok": ok, "tiempo_s": round(t, 1), "error": err}
    if not ok:
        log.error(f"analytics.py falló: {err}")
        return resultados

    # ── Paso 3: insights.py (opcional — requiere API key) ─────────────────────
    if api_key:
        cmd_insights = [
            python, str(INSIGHTS),
            "--input", str(EVAL_METRICS),
            "--output", str(EVAL_INSIGHTS),
            "--api-key", api_key,
            "--modelo", groq_modelo,
            "--estrategia", "B",
        ]
        ok, t, err = ejecutar_comando(cmd_insights, "insights.py")
        resultados["insights"] = {"ok": ok, "tiempo_s": round(t, 1), "error": err}
    else:
        log.warning("Sin API key — se omite insights.py. Las métricas de LLM no se calcularán.")
        resultados["insights"] = {"ok": False, "tiempo_s": 0, "error": "Sin API key"}

    return resultados


# ─────────────────────────────────────────────────────────────────────────────
# PASO 2: MÉTRICAS DE CALIDAD DEL STITCHING
# ─────────────────────────────────────────────────────────────────────────────

def evaluar_consistencia(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Métrica 1 — Consistencia: % de trayectorias sin solapamiento temporal.
    Debe ser 100%. Cualquier violación es un bug en el algoritmo.
    """
    log.info("Evaluando consistencia temporal …")
    total = 0
    violaciones = 0
    detalles_violaciones = []

    for pid, grp in df.sort_values("journey_order").groupby("person_id"):
        total += 1
        filas = list(grp.sort_values("journey_order").itertuples())
        for i in range(len(filas) - 1):
            if filas[i].exit_time > filas[i + 1].entry_time:
                violaciones += 1
                detalles_violaciones.append({
                    "person_id": pid,
                    "zona_a": filas[i].zone_id,
                    "zona_b": filas[i + 1].zone_id,
                    "exit_a": str(filas[i].exit_time),
                    "entry_b": str(filas[i + 1].entry_time),
                })
                break  # Una violación por persona es suficiente

    pct = round(100 * (total - violaciones) / total, 2) if total > 0 else 0.0
    return {
        "trayectorias_totales": int(total),
        "trayectorias_con_violacion": int(violaciones),
        "consistencia_pct": pct,
        "supera_umbral": pct == 100.0,
        "primeras_violaciones": detalles_violaciones[:5],
    }


def evaluar_cobertura(df_journeys: pd.DataFrame, df_eventos: pd.DataFrame) -> Dict[str, Any]:
    """
    Métrica 2 — Cobertura: % de eventos del dataset original asignados
    a alguna trayectoria.
    """
    log.info("Evaluando cobertura de eventos …")

    # Los event_ids asignados están en source_events (separados por ;)
    if "source_events" not in df_journeys.columns:
        return {"cobertura_pct": 0.0, "error": "columna source_events no encontrada"}

    ids_asignados = set()
    for val in df_journeys["source_events"].dropna():
        for eid in str(val).split(";"):
            eid = eid.strip()
            if eid:
                ids_asignados.add(eid)

    total_eventos = len(df_eventos)
    asignados = len(ids_asignados)
    pct = round(100 * asignados / total_eventos, 2) if total_eventos > 0 else 0.0

    return {
        "eventos_totales": int(total_eventos),
        "eventos_asignados": int(asignados),
        "cobertura_pct": pct,
        "supera_umbral": pct >= 80.0,  # umbral razonable
    }


def evaluar_completitud(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Métrica 3 — Completitud: % de trayectorias con entrada en Z_E
    y salida en Z_E o Z_CK.
    """
    log.info("Evaluando completitud de trayectorias …")
    total = 0
    completas = 0

    for pid, grp in df.sort_values("journey_order").groupby("person_id"):
        total += 1
        zonas = grp.sort_values("journey_order")["zone_id"].tolist()
        if not zonas:
            continue
        primera = zonas[0]
        ultima = zonas[-1]
        if primera in ZONAS_ENTRADA and ultima in ZONAS_SALIDA:
            completas += 1

    pct = round(100 * completas / total, 2) if total > 0 else 0.0
    return {
        "trayectorias_totales": int(total),
        "trayectorias_completas": int(completas),
        "completitud_pct": pct,
        "supera_umbral": pct >= 30.0,  # No todas las visitas tienen entrada/salida limpia
    }


def evaluar_plausibilidad_temporal(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Métrica 4 — Plausibilidad temporal: distribución de gaps entre
    zonas consecutivas en la misma trayectoria.
    """
    log.info("Evaluando plausibilidad temporal …")
    gaps = []

    for _, grp in df.sort_values("journey_order").groupby("person_id"):
        filas = list(grp.sort_values("journey_order").itertuples())
        for i in range(len(filas) - 1):
            gap = (filas[i + 1].entry_time - filas[i].exit_time).total_seconds()
            if gap >= 0:
                gaps.append(gap)

    if not gaps:
        return {"error": "sin gaps calculables"}

    arr = np.array(gaps)
    return {
        "n_gaps": int(len(arr)),
        "media_s": round(float(arr.mean()), 1),
        "mediana_s": round(float(np.median(arr)), 1),
        "p90_s": round(float(np.percentile(arr, 90)), 1),
        "p99_s": round(float(np.percentile(arr, 99)), 1),
        "distribucion": {
            "0_20s_normal_pct": round(100 * np.sum(arr <= 20) / len(arr), 1),
            "20_60s_plausible_pct": round(100 * np.sum((arr > 20) & (arr <= 60)) / len(arr), 1),
            "60_180s_sospechoso_pct": round(100 * np.sum((arr > 60) & (arr <= 180)) / len(arr), 1),
            "mas_180s_pct": round(100 * np.sum(arr > 180) / len(arr), 1),
        },
        "supera_umbral": float(np.median(arr)) <= 60.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PASO 3: MÉTRICAS DE CALIDAD DEL LLM
# ─────────────────────────────────────────────────────────────────────────────

def evaluar_deteccion_anomalias(
    insights: List[Dict],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Métrica 5 — Detección de anomalías: % de anomalías calculadas en
    metrics.json que aparecen referenciadas en los insights del LLM.
    """
    log.info("Evaluando detección de anomalías …")

    anomalias_reales = metrics.get("anomalias", {}).get("anomalias_trafico", [])
    n_anomalias = len(anomalias_reales)

    if n_anomalias == 0:
        return {
            "anomalias_en_metrics": 0,
            "anomalias_en_insights": 0,
            "deteccion_pct": 100.0,
            "nota": "No había anomalías que detectar",
            "supera_umbral": True,
        }

    # Buscar menciones de zonas anómalas en los insights
    zonas_anomalas = {a["zone_id"] for a in anomalias_reales}
    insights_anomalia = [i for i in insights if i.get("categoria") in ("anomalia", "anomalía")]

    zonas_mencionadas = set()
    for ins in insights_anomalia:
        texto = (ins.get("observacion", "") + " " + ins.get("titulo", "")).lower()
        for zona in zonas_anomalas:
            if zona.lower() in texto:
                zonas_mencionadas.add(zona)

    detectadas = len(zonas_mencionadas)
    pct = round(100 * detectadas / len(zonas_anomalas), 1) if zonas_anomalas else 100.0

    return {
        "anomalias_en_metrics": int(n_anomalias),
        "zonas_anomalas": list(zonas_anomalas),
        "zonas_mencionadas_en_insights": list(zonas_mencionadas),
        "deteccion_pct": pct,
        "supera_umbral": pct >= 50.0,
    }


def evaluar_precision_numerica(
    insights: List[Dict],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Métrica 6 — Precisión numérica: % de valores numéricos en los insights
    que son verificables en metrics.json.

    Estrategia: extraer números de los insights y comprobar si alguno
    aparece en los valores numéricos del metrics.json (±10% tolerancia).
    """
    import re
    log.info("Evaluando precisión numérica …")

    # Extraer todos los valores numéricos de metrics.json
    def extraer_numeros_json(obj: Any, profundidad: int = 0) -> List[float]:
        if profundidad > 5:
            return []
        nums = []
        if isinstance(obj, (int, float)) and not isinstance(obj, bool):
            nums.append(float(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                nums.extend(extraer_numeros_json(v, profundidad + 1))
        elif isinstance(obj, list):
            for item in obj:
                nums.extend(extraer_numeros_json(item, profundidad + 1))
        return nums

    numeros_metrics = set(extraer_numeros_json(metrics))

    # Extraer números de los insights
    verificables = 0
    total_numeros = 0

    for ins in insights:
        texto = ins.get("observacion", "") + " " + ins.get("titulo", "")
        numeros_insight = re.findall(r"\b\d+(?:[.,]\d+)?\b", texto)
        for num_str in numeros_insight:
            try:
                num = float(num_str.replace(",", "."))
                if num < 1:  # Ignorar decimales muy pequeños
                    continue
                total_numeros += 1
                # Verificar si el número está en metrics.json con ±10% tolerancia
                for m in numeros_metrics:
                    if m > 0 and abs(num - m) / m <= 0.10:
                        verificables += 1
                        break
            except ValueError:
                continue

    pct = round(100 * verificables / total_numeros, 1) if total_numeros > 0 else 0.0
    return {
        "numeros_en_insights": int(total_numeros),
        "numeros_verificables": int(verificables),
        "precision_pct": pct,
        "supera_umbral": pct >= 50.0,
        "nota": "Tolerancia ±10% respecto a valores en metrics.json",
    }


def evaluar_ausencia_alucinacion(
    insights: List[Dict],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Métrica complementaria — Ausencia de alucinación:
    Verifica que las zonas mencionadas en los insights existan en metrics.json.
    """
    import re
    log.info("Evaluando ausencia de alucinación …")

    # Zonas válidas según metrics.json
    zonas_validas = set()
    for zona_data in metrics.get("zonas", {}).get("por_zona", []):
        zonas_validas.add(zona_data.get("zone_id", ""))

    # Buscar referencias a zonas en los insights
    patron_zona = re.compile(r"\bZ_[A-Z]+\d*\b")
    zonas_mencionadas = set()
    for ins in insights:
        texto = ins.get("observacion", "") + " " + ins.get("titulo", "") + " " + ins.get("recomendacion", "")
        for zona in patron_zona.findall(texto):
            zonas_mencionadas.add(zona)

    zonas_inventadas = zonas_mencionadas - zonas_validas
    zonas_correctas = zonas_mencionadas & zonas_validas

    pct_correctas = round(
        100 * len(zonas_correctas) / len(zonas_mencionadas), 1
    ) if zonas_mencionadas else 100.0

    return {
        "zonas_en_metrics": list(sorted(zonas_validas)),
        "zonas_en_insights": list(sorted(zonas_mencionadas)),
        "zonas_no_existentes": list(sorted(zonas_inventadas)),
        "pct_zonas_correctas": pct_correctas,
        "supera_umbral": len(zonas_inventadas) == 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# GENERACIÓN DEL REPORT DE EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def imprimir_resumen(reporte: Dict[str, Any]) -> None:
    """Imprime un resumen legible en consola."""
    sep = "=" * 60
    sep2 = "-" * 60

    print(f"\n{sep}")
    print("  EVALUATION REPORT - RETAIL INTELLIGENCE PIPELINE")
    print(sep)

    # Pipeline execution
    pipeline = reporte.get("pipeline", {})
    print(f"\n{'EJECUCION DEL PIPELINE':}")
    print(sep2)
    for modulo, info in pipeline.items():
        estado = "[OK]" if info.get("ok") else "[FAIL]"
        t = info.get("tiempo_s", 0)
        print(f"  {modulo:<15} {estado}   ({t:.1f} s)")

    # Métricas de stitching
    print(f"\n{'METRICAS DE STITCHING':}")
    print(sep2)
    metricas = reporte.get("metricas_stitching", {})

    def fila(nombre: str, valor: Any, umbral: bool) -> str:
        check = "[OK]" if umbral else "[WARN]"
        return f"  {check} {nombre:<35} {valor}"

    if "consistencia" in metricas:
        m = metricas["consistencia"]
        print(fila("Consistencia temporal", f"{m['consistencia_pct']}%", m["supera_umbral"]))

    if "cobertura" in metricas:
        m = metricas["cobertura"]
        print(fila("Cobertura de eventos", f"{m['cobertura_pct']}%", m["supera_umbral"]))

    if "completitud" in metricas:
        m = metricas["completitud"]
        print(fila("Completitud trayectorias", f"{m['completitud_pct']}%", m["supera_umbral"]))

    if "plausibilidad" in metricas:
        m = metricas["plausibilidad"]
        print(fila("Plausibilidad (mediana gap)", f"{m['mediana_s']}s", m["supera_umbral"]))

    # Métricas de LLM
    print(f"\n{'METRICAS DE LLM':}")
    print(sep2)
    metricas_llm = reporte.get("metricas_llm", {})

    if not metricas_llm:
        print("  [WARN] No disponibles (sin API key o insights.py fallo)")
    else:
        if "deteccion_anomalias" in metricas_llm:
            m = metricas_llm["deteccion_anomalias"]
            print(fila("Deteccion de anomalias", f"{m['deteccion_pct']}%", m["supera_umbral"]))

        if "precision_numerica" in metricas_llm:
            m = metricas_llm["precision_numerica"]
            print(fila("Precision numerica", f"{m['precision_pct']}%", m["supera_umbral"]))

        if "ausencia_alucinacion" in metricas_llm:
            m = metricas_llm["ausencia_alucinacion"]
            print(fila("Zonas sin alucinacion", f"{m['pct_zonas_correctas']}%", m["supera_umbral"]))

    # Resumen final
    print(f"\n{sep}")
    tiempo_total = reporte.get("tiempo_total_s", 0)
    print(f"  Tiempo total de evaluacion: {tiempo_total:.1f} s")
    print(f"  Reporte guardado en: {reporte.get('output_path', '')}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar(
    data_path: Path,
    output_path: Path,
    api_key: str,
    groq_modelo: str,
) -> None:
    t_inicio = time.perf_counter()

    reporte: Dict[str, Any] = {
        "dataset_validacion": str(data_path),
        "output_path": str(output_path),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # ── Paso 1: Ejecutar el pipeline ─────────────────────────────────────────
    log.info("=== FASE 1: Ejecutando pipeline ===")
    resultados_pipeline = ejecutar_pipeline(data_path, api_key, groq_modelo)
    reporte["pipeline"] = resultados_pipeline

    # Verificar que stitcher y analytics funcionaron
    if not resultados_pipeline.get("stitcher", {}).get("ok"):
        log.error("stitcher.py falló — no se pueden calcular métricas de stitching")
        reporte["error"] = "stitcher.py falló"
        _guardar_reporte(reporte, output_path)
        return

    if not resultados_pipeline.get("analytics", {}).get("ok"):
        log.error("analytics.py falló — no se pueden calcular métricas de LLM")

    # ── Paso 2: Cargar datos generados ───────────────────────────────────────
    log.info("=== FASE 2: Cargando datos generados ===")

    # Cargar journeys
    df_journeys = pd.read_csv(EVAL_JOURNEYS, dtype=str)
    df_journeys["entry_time"] = pd.to_datetime(df_journeys["entry_time"])
    df_journeys["exit_time"] = pd.to_datetime(df_journeys["exit_time"])
    df_journeys["journey_order"] = pd.to_numeric(df_journeys["journey_order"], errors="coerce").fillna(1).astype(int)
    df_journeys["dwell_s"] = pd.to_numeric(df_journeys["dwell_s"], errors="coerce").fillna(0)

    # Cargar eventos originales
    df_eventos = pd.read_csv(data_path, dtype=str)

    # Cargar metrics si existe
    metrics = {}
    if EVAL_METRICS.exists():
        with open(EVAL_METRICS, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    # Cargar insights si existe
    insights_data = {}
    insights_lista = []
    if EVAL_INSIGHTS.exists():
        with open(EVAL_INSIGHTS, "r", encoding="utf-8") as f:
            insights_data = json.load(f)
        # Soportar modo comparación
        if insights_data.get("modo") == "comparacion":
            insights_data = insights_data.get("resultado_B", {})
        insights_lista = insights_data.get("insights", [])

    # ── Paso 3: Métricas de stitching ────────────────────────────────────────
    log.info("=== FASE 3: Evaluando calidad del stitching ===")
    reporte["metricas_stitching"] = {
        "consistencia": evaluar_consistencia(df_journeys),
        "cobertura": evaluar_cobertura(df_journeys, df_eventos),
        "completitud": evaluar_completitud(df_journeys),
        "plausibilidad": evaluar_plausibilidad_temporal(df_journeys),
    }

    # ── Paso 4: Métricas de LLM ──────────────────────────────────────────────
    if insights_lista and metrics:
        log.info("=== FASE 4: Evaluando calidad del LLM ===")
        reporte["metricas_llm"] = {
            "deteccion_anomalias": evaluar_deteccion_anomalias(insights_lista, metrics),
            "precision_numerica": evaluar_precision_numerica(insights_lista, metrics),
            "ausencia_alucinacion": evaluar_ausencia_alucinacion(insights_lista, metrics),
        }
    else:
        log.warning("Sin insights disponibles — omitiendo métricas de LLM")
        reporte["metricas_llm"] = {}

    # ── Paso 5: Guardar y mostrar ─────────────────────────────────────────────
    reporte["tiempo_total_s"] = round(time.perf_counter() - t_inicio, 1)
    _guardar_reporte(reporte, output_path)
    imprimir_resumen(reporte)


def _guardar_reporte(reporte: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(reporte, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"Reporte guardado en {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

def leer_api_key_desde_archivo() -> str:
    """
    Lee la API key desde ApiKey.txt si existe.
    Si no existe, intenta leerla de la variable de entorno GROQ_API_KEY.
    """
    archivo_api = Path("ApiKey.txt")
    
    # Primero intentar leer desde ApiKey.txt
    if archivo_api.exists():
        try:
            with open(archivo_api, "r", encoding="utf-8") as f:
                api_key = f.read().strip()
                if api_key:
                    log.info("API key cargada desde ApiKey.txt")
                    return api_key
        except Exception as e:
            log.warning(f"Error leyendo ApiKey.txt: {e}")
    
    # Fallback: variable de entorno
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if api_key:
        log.info("API key cargada desde variable de entorno GROQ_API_KEY")
    
    return api_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retail Intelligence — Harness de Evaluación (evaluate.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Dataset de validación en formato CSV (mismo formato que events.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation_report.json"),
        help="Ruta de salida para el reporte de evaluación",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=leer_api_key_desde_archivo(),
        help="Groq API key para evaluar los insights del LLM (opcional)",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default="llama-3.3-70b-versatile",
        help="Modelo Groq a usar para los insights",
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

    if not args.data.exists():
        log.error(f"Dataset no encontrado: {args.data}")
        sys.exit(1)

    ejecutar(args.data, args.output, args.api_key, args.modelo)


if __name__ == "__main__":
    main()