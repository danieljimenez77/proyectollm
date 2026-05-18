"""
analytics.py — Retail Intelligence: Pipeline Analítico
=======================================================
Lee journeys.csv y produce metrics.json con todas las métricas
necesarias para alimentar el motor de insights con LLM.

Principio fundamental: la LLM NUNCA accede a los datos en bruto.
Solo recibe este JSON. Toda la computación ocurre aquí.

Uso:
    python analytics.py --input output/journeys.csv --output output/metrics.json

Autor: Proyecto Universitario Retail Intelligence
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────

# Sugerido por la IA para tener un logging estructurado y fácil de seguir durante la ejecución y si falla saber que paso
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────────────

ZONAS_ENTRADA = {"Z_E1", "Z_E2"}
ZONAS_CAJA = {"Z_C1", "Z_C2", "Z_C3", "Z_CK"}
ZONAS_NAVEGACION = {f"Z_N{i}" for i in range(1, 11)}
ZONAS_SECCION = {f"Z_S{i}" for i in range(1, 8)}
ZONAS_SALIDA = ZONAS_ENTRADA | {"Z_CK"}

# Umbral para considerar un evento linger (dwell significativo)
DWELL_MINIMO_S = 5


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE DATOS
# ─────────────────────────────────────────────────────────────────────────────

def cargar_journeys(ruta: Path) -> pd.DataFrame:
    """
    Carga journeys.csv y normaliza tipos.
    Cada fila es una visita de una persona a una zona.
    """
    log.info(f"Cargando journeys desde {ruta} …")
    df = pd.read_csv(ruta, dtype=str)

    # Columnas obligatorias
    obligatorias = {
        "person_id", "journey_order", "zone_id",
        "entry_time", "exit_time", "dwell_s",
        "gender", "age_range", "visit_date", "hour_of_day",
    }
    faltantes = obligatorias - set(df.columns)
    if faltantes:
        raise ValueError(f"Columnas faltantes en journeys.csv: {faltantes}")

    # Conversión de tipos
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["dwell_s"] = pd.to_numeric(df["dwell_s"], errors="coerce").fillna(0)
    df["journey_order"] = pd.to_numeric(df["journey_order"], errors="coerce").fillna(1).astype(int)
    df["hour_of_day"] = pd.to_numeric(df["hour_of_day"], errors="coerce").fillna(0).astype(int)
    df["visit_date"] = pd.to_datetime(df["visit_date"])

    # Normalizar demográficos vacíos a None
    df["gender"] = df["gender"].replace("", None)
    df["age_range"] = df["age_range"].replace("", None)

    # Familia de zona
    df["zona_familia"] = df["zone_id"].apply(_familia_zona)

    log.info(
        f"Cargados {len(df):,} registros | "
        f"{df['person_id'].nunique():,} personas | "
        f"{df['visit_date'].nunique()} días"
    )
    return df


def _familia_zona(zone_id: str) -> str:
    """Devuelve la familia de una zona: entrada, caja, navegacion, seccion, desconocida."""
    if zone_id in ZONAS_ENTRADA:
        return "entrada"
    if zone_id in ZONAS_CAJA:
        return "caja"
    if zone_id in ZONAS_NAVEGACION:
        return "navegacion"
    if zone_id in ZONAS_SECCION:
        return "seccion"
    return "desconocida"


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 1: MÉTRICAS DE TRÁFICO
# ─────────────────────────────────────────────────────────────────────────────

def calcular_metricas_trafico(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Métricas globales de afluencia:
    - Visitantes únicos por día
    - Visitantes únicos por hora del día (agregado semanal)
    - Día más y menos concurrido
    - Hora pico y hora valle
    - Tiempo medio de visita a la tienda (de entrada a salida total)
    """
    log.info("Calculando métricas de tráfico …")

    # ── Visitantes por día ────────────────────────────────────────────────────
    visitantes_dia = (
        df.groupby("visit_date")["person_id"]
        .nunique()
        .reset_index()
        .rename(columns={"person_id": "visitantes"})
    )
    visitantes_dia["dia_semana"] = visitantes_dia["visit_date"].dt.day_name()
    visitantes_dia["visit_date"] = visitantes_dia["visit_date"].dt.strftime("%Y-%m-%d")

    # ── Visitantes por hora (media de la semana) ──────────────────────────────
    visitantes_hora = (
        df.groupby("hour_of_day")["person_id"]
        .nunique()
        .reset_index()
        .rename(columns={"person_id": "visitantes_unicos_hora"})
    )

    # ── Duración total de visita por persona ──────────────────────────────────
    # entry_time mínimo → exit_time máximo por persona
    duracion_persona = (
        df.groupby("person_id")
        .agg(
            entrada_tienda=("entry_time", "min"),
            salida_tienda=("exit_time", "max"),
        )
        .assign(
            duracion_total_s=lambda x: (
                x["salida_tienda"] - x["entrada_tienda"]
            ).dt.total_seconds()
        )
    )
    # Filtrar duraciones negativas o imposibles (> 4 h)
    duracion_valida = duracion_persona[
        (duracion_persona["duracion_total_s"] > 0) &
        (duracion_persona["duracion_total_s"] < 14400)
    ]["duracion_total_s"]

    # ── Resumen ───────────────────────────────────────────────────────────────
    total_visitantes = df["person_id"].nunique()
    dia_max = visitantes_dia.loc[visitantes_dia["visitantes"].idxmax()]
    dia_min = visitantes_dia.loc[visitantes_dia["visitantes"].idxmin()]
    hora_max = visitantes_hora.loc[visitantes_hora["visitantes_unicos_hora"].idxmax()]
    hora_min = visitantes_hora.loc[visitantes_hora["visitantes_unicos_hora"].idxmin()]

    return {
        "total_visitantes_semana": int(total_visitantes),
        "media_visitantes_dia": round(visitantes_dia["visitantes"].mean(), 1),
        "visitantes_por_dia": visitantes_dia.to_dict(orient="records"),
        "visitantes_por_hora": visitantes_hora.to_dict(orient="records"),
        "dia_mas_concurrido": {
            "fecha": dia_max["visit_date"],
            "dia_semana": dia_max["dia_semana"],
            "visitantes": int(dia_max["visitantes"]),
        },
        "dia_menos_concurrido": {
            "fecha": dia_min["visit_date"],
            "dia_semana": dia_min["dia_semana"],
            "visitantes": int(dia_min["visitantes"]),
        },
        "hora_pico": {
            "hora": int(hora_max["hour_of_day"]),
            "visitantes_unicos": int(hora_max["visitantes_unicos_hora"]),
        },
        "hora_valle": {
            "hora": int(hora_min["hour_of_day"]),
            "visitantes_unicos": int(hora_min["visitantes_unicos_hora"]),
        },
        "duracion_media_visita_min": round(duracion_valida.mean() / 60, 1) if len(duracion_valida) > 0 else None,
        "duracion_mediana_visita_min": round(duracion_valida.median() / 60, 1) if len(duracion_valida) > 0 else None,
        "duracion_p90_visita_min": round(float(np.percentile(duracion_valida, 90)) / 60, 1) if len(duracion_valida) > 0 else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 2: MÉTRICAS POR ZONA
# ─────────────────────────────────────────────────────────────────────────────

def calcular_metricas_zona(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Por cada zona:
    - Tráfico total (visitantes únicos)
    - Dwell time medio, mediana y p90 (solo filas con dwell > DWELL_MINIMO_S)
    - Tasa de parada: visitantes con dwell significativo / visitantes totales
    - Top-10 secuencias de zonas consecutivas más frecuentes
    """
    log.info("Calculando métricas por zona …")

    # ── Tráfico y dwell por zona ──────────────────────────────────────────────
    metricas_zona: List[Dict] = []
    for zona, grp in df.groupby("zone_id"):
        total_visitas = len(grp)
        visitantes_unicos = grp["person_id"].nunique()

        # Dwell: solo filas con permanencia real
        dwell_grp = grp[grp["dwell_s"] > DWELL_MINIMO_S]["dwell_s"]
        visitas_con_dwell = len(dwell_grp)
        tasa_parada = round(visitas_con_dwell / total_visitas, 3) if total_visitas > 0 else 0.0

        metricas_zona.append({
            "zone_id": zona,
            "familia": _familia_zona(zona),
            "total_visitas": int(total_visitas),
            "visitantes_unicos": int(visitantes_unicos),
            "tasa_parada": tasa_parada,
            "dwell_medio_s": round(dwell_grp.mean(), 1) if len(dwell_grp) > 0 else 0.0,
            "dwell_mediana_s": round(dwell_grp.median(), 1) if len(dwell_grp) > 0 else 0.0,
            "dwell_p90_s": round(float(np.percentile(dwell_grp, 90)), 1) if len(dwell_grp) > 0 else 0.0,
        })

    metricas_zona.sort(key=lambda x: x["visitantes_unicos"], reverse=True)

    # ── Top-10 secuencias de zonas ────────────────────────────────────────────
    secuencias = _calcular_secuencias(df, top_n=10)

    return {
        "por_zona": metricas_zona,
        "top10_secuencias": secuencias,
    }


def _calcular_secuencias(df: pd.DataFrame, top_n: int = 10) -> List[Dict]:
    """
    Extrae pares de zonas consecutivas dentro de cada trayectoria
    y devuelve los top_n más frecuentes.
    """
    conteo: Counter = Counter()

    for _, persona in df.sort_values(["person_id", "journey_order"]).groupby("person_id"):
        zonas = persona["zone_id"].tolist()
        for a, b in pairwise(zonas):
            if a != b:  # ignorar auto-transiciones
                conteo[(a, b)] += 1

    resultado = []
    for (origen, destino), frecuencia in conteo.most_common(top_n):
        resultado.append({
            "origen": origen,
            "destino": destino,
            "frecuencia": int(frecuencia),
        })
    return resultado


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 3: FUNIL DE CLIENTE
# ─────────────────────────────────────────────────────────────────────────────

def calcular_funil(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Funil de conversión desde entrada hasta caja:
    - Total que entraron (pasaron por Z_E)
    - Total que alcanzaron cada familia de zona
    - Tasa de conversión a caja
    - Perfil demográfico de los que NO llegaron a caja
    - Zonas donde se pierde más tráfico (mayor drop-off)
    """
    log.info("Calculando funil de cliente …")

    # Personas que visitaron cada familia de zona
    personas_por_familia = (
        df.groupby("zona_familia")["person_id"]
        .apply(set)
    )

    def n_personas(familia: str) -> int:
        return len(personas_por_familia.get(familia, set()))

    personas_entrada = personas_por_familia.get("entrada", set())
    personas_caja = personas_por_familia.get("caja", set())
    personas_navegacion = personas_por_familia.get("navegacion", set())
    personas_seccion = personas_por_familia.get("seccion", set())

    total_entraron = len(personas_entrada)
    total_caja = len(personas_caja)
    total_navegacion = len(personas_navegacion)
    total_seccion = len(personas_seccion)
    total_sin_caja = len(personas_entrada - personas_caja)

    tasa_conversion = round(total_caja / total_entraron, 3) if total_entraron > 0 else 0.0

    # ── Perfil de los que no llegaron a caja ─────────────────────────────────
    ids_sin_caja = personas_entrada - personas_caja
    df_sin_caja = df[df["person_id"].isin(ids_sin_caja)].drop_duplicates("person_id")

    perfil_sin_caja = {
        "total": int(len(ids_sin_caja)),
        "genero": _distribucion(df_sin_caja, "gender"),
        "edad": _distribucion(df_sin_caja, "age_range"),
        "zonas_mas_visitadas": (
            df[df["person_id"].isin(ids_sin_caja)]
            .groupby("zone_id")["person_id"].nunique()
            .sort_values(ascending=False)
            .head(5)
            .reset_index()
            .rename(columns={"person_id": "visitantes"})
            .to_dict(orient="records")
        ),
    }

    # ── Drop-off por zona (personas que visitaron pero no continuaron) ─────────
    dropoff = _calcular_dropoff(df)

    # ── Funil por zona específica de caja ─────────────────────────────────────
    funil_cajas = []
    for caja in sorted(ZONAS_CAJA):
        personas_esta_caja = set(df[df["zone_id"] == caja]["person_id"].unique())
        funil_cajas.append({
            "zona": caja,
            "visitantes": int(len(personas_esta_caja)),
            "pct_del_total": round(100 * len(personas_esta_caja) / total_entraron, 1) if total_entraron > 0 else 0.0,
        })

    return {
        "total_entraron": int(total_entraron),
        "total_navegacion": int(total_navegacion),
        "total_seccion": int(total_seccion),
        "total_llegaron_caja": int(total_caja),
        "total_sin_caja": int(total_sin_caja),
        "tasa_conversion_caja": tasa_conversion,
        "pct_conversion": round(tasa_conversion * 100, 1),
        "funil_por_caja": funil_cajas,
        "perfil_sin_caja": perfil_sin_caja,
        "top5_zonas_dropoff": dropoff,
    }


def _calcular_dropoff(df: pd.DataFrame) -> List[Dict]:
    """
    Para cada zona, calcula cuántas personas entraron pero no pasaron
    a ninguna zona posterior. Indica dónde se abandona el recorrido.
    """
    # Última zona visitada por cada persona
    ultima_zona = (
        df.sort_values("journey_order")
        .groupby("person_id")["zone_id"]
        .last()
        .reset_index()
        .rename(columns={"zone_id": "ultima_zona"})
    )
    conteo_dropoff = ultima_zona["ultima_zona"].value_counts().reset_index()
    conteo_dropoff.columns = ["zona", "abandonos"]

    # Excluir zonas de salida naturales
    conteo_dropoff = conteo_dropoff[~conteo_dropoff["zona"].isin(ZONAS_SALIDA)]

    return conteo_dropoff.head(5).to_dict(orient="records")


def _distribucion(df_sub: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Devuelve distribución porcentual de una columna demográfica."""
    total = len(df_sub)
    if total == 0:
        return {}
    conteo = df_sub[col].dropna().value_counts()
    return {
        k: {"n": int(v), "pct": round(100 * v / total, 1)}
        for k, v in conteo.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 4: SEGMENTACIÓN DEMOGRÁFICA
# ─────────────────────────────────────────────────────────────────────────────

def calcular_demograficos(df: pd.DataFrame) -> Dict[str, Any]:
    """
    - Distribución de género y edad globales
    - Distribución por hora del día
    - Dwell medio por segmento demográfico
    - Dwell medio por segmento y zona (top zonas)
    """
    log.info("Calculando segmentación demográfica …")

    # ── Distribución global ────────────────────────────────────────────────────
    personas = df.drop_duplicates("person_id")
    dist_genero = _distribucion(personas, "gender")
    dist_edad = _distribucion(personas, "age_range")

    # ── Por hora del día ──────────────────────────────────────────────────────
    por_hora = []
    for hora, grp in df.groupby("hour_of_day"):
        personas_hora = grp.drop_duplicates("person_id")
        por_hora.append({
            "hora": int(hora),
            "visitantes_total": int(personas_hora["person_id"].nunique()),
            "genero": _distribucion(personas_hora, "gender"),
            "edad": _distribucion(personas_hora, "age_range"),
        })

    # ── Dwell medio por segmento ──────────────────────────────────────────────
    dwell_df = df[df["dwell_s"] > DWELL_MINIMO_S]

    dwell_genero = (
        dwell_df.groupby("gender")["dwell_s"]
        .agg(["mean", "median", "count"])
        .round(1)
        .reset_index()
        .rename(columns={"mean": "dwell_medio_s", "median": "dwell_mediana_s", "count": "n_visitas"})
        .to_dict(orient="records")
    )

    dwell_edad = (
        dwell_df.groupby("age_range")["dwell_s"]
        .agg(["mean", "median", "count"])
        .round(1)
        .reset_index()
        .rename(columns={"mean": "dwell_medio_s", "median": "dwell_mediana_s", "count": "n_visitas"})
        .to_dict(orient="records")
    )

    # ── Dwell por segmento de género y zona (top 5 zonas por tráfico) ─────────
    top_zonas = (
        df.groupby("zone_id")["person_id"].nunique()
        .nlargest(5).index.tolist()
    )
    dwell_genero_zona = []
    for zona in top_zonas:
        df_zona = dwell_df[dwell_df["zone_id"] == zona]
        for genero, grp in df_zona.groupby("gender"):
            dwell_genero_zona.append({
                "zone_id": zona,
                "gender": genero,
                "dwell_medio_s": round(grp["dwell_s"].mean(), 1),
                "n_visitas": int(len(grp)),
            })

    return {
        "distribucion_global": {
            "genero": dist_genero,
            "edad": dist_edad,
        },
        "por_hora": por_hora,
        "dwell_por_genero": dwell_genero,
        "dwell_por_edad": dwell_edad,
        "dwell_por_genero_y_zona": dwell_genero_zona,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 5: DETECCIÓN DE ANOMALÍAS
# ─────────────────────────────────────────────────────────────────────────────

def calcular_anomalias(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Estrategia:
    - Calcular media y desviación estándar de tráfico por (zona, hora)
      usando los primeros 6 días como baseline.
    - Identificar combinaciones (zona, hora) donde el día 7 se desvía
      más de 2σ de la media baseline.
    - Reportar también anomalías de dwell time.
    """
    log.info("Calculando anomalías …")

    fechas = sorted(df["visit_date"].dt.date.unique())
    if len(fechas) < 2:
        log.warning("Menos de 2 días disponibles — no es posible calcular anomalías.")
        return {"error": "datos_insuficientes", "anomalias_trafico": [], "anomalias_dwell": []}

    # Los primeros N-1 días son baseline; el último es el día de evaluación
    dias_baseline = fechas[:-1]
    dia_eval = fechas[-1]

    log.info(f"Baseline: {dias_baseline[0]} → {dias_baseline[-1]} | Evaluación: {dia_eval}")

    # ── Tráfico por zona, hora y día ─────────────────────────────────────────
    df["fecha_solo"] = df["visit_date"].dt.date
    trafico = (
        df.groupby(["fecha_solo", "zone_id", "hour_of_day"])["person_id"]
        .nunique()
        .reset_index()
        .rename(columns={"person_id": "visitantes"})
    )

    baseline_trafico = trafico[trafico["fecha_solo"].isin(dias_baseline)]
    eval_trafico = trafico[trafico["fecha_solo"] == dia_eval]

    # Estadísticas baseline por (zona, hora)
    stats_trafico = (
        baseline_trafico.groupby(["zone_id", "hour_of_day"])["visitantes"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "media", "std": "std", "count": "n_dias"})
    )
    stats_trafico["std"] = stats_trafico["std"].fillna(0)

    # Merge con día de evaluación
    comparacion = eval_trafico.merge(
        stats_trafico,
        on=["zone_id", "hour_of_day"],
        how="left",
    )
    comparacion["media"] = comparacion["media"].fillna(0)
    comparacion["std"] = comparacion["std"].fillna(0)

    # Calcular desviación en sigmas
    comparacion["desviacion_sigma"] = comparacion.apply(
        lambda r: (r["visitantes"] - r["media"]) / r["std"]
        if r["std"] > 0 else 0.0,
        axis=1,
    )
    comparacion["delta_absoluto"] = comparacion["visitantes"] - comparacion["media"]

    # Filtrar anomalías significativas (>2σ) con al menos 2 días de baseline
    anomalias_raw = comparacion[
        (comparacion["desviacion_sigma"].abs() >= 2.0) &
        (comparacion["n_dias"] >= 2)
    ].copy()

    anomalias_trafico = []
    for _, row in anomalias_raw.sort_values("desviacion_sigma", key=abs, ascending=False).iterrows():
        tipo = "pico_inesperado" if row["desviacion_sigma"] > 0 else "caida_inesperada"
        anomalias_trafico.append({
            "zone_id": row["zone_id"],
            "hora": int(row["hour_of_day"]),
            "fecha": str(dia_eval),
            "visitantes_observados": int(row["visitantes"]),
            "media_baseline": round(row["media"], 1),
            "std_baseline": round(row["std"], 1),
            "desviacion_sigma": round(row["desviacion_sigma"], 2),
            "delta_absoluto": round(row["delta_absoluto"], 1),
            "tipo": tipo,
        })

    # ── Anomalías de dwell time ────────────────────────────────────────────────
    dwell_zona_hora = (
        df[df["dwell_s"] > DWELL_MINIMO_S]
        .groupby(["fecha_solo", "zone_id", "hour_of_day"])["dwell_s"]
        .mean()
        .reset_index()
        .rename(columns={"dwell_s": "dwell_medio"})
    )

    baseline_dwell = dwell_zona_hora[dwell_zona_hora["fecha_solo"].isin(dias_baseline)]
    eval_dwell = dwell_zona_hora[dwell_zona_hora["fecha_solo"] == dia_eval]

    stats_dwell = (
        baseline_dwell.groupby(["zone_id", "hour_of_day"])["dwell_medio"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "media", "std": "std", "count": "n_dias"})
    )
    stats_dwell["std"] = stats_dwell["std"].fillna(0)

    comp_dwell = eval_dwell.merge(stats_dwell, on=["zone_id", "hour_of_day"], how="left")
    comp_dwell["media"] = comp_dwell["media"].fillna(0)
    comp_dwell["std"] = comp_dwell["std"].fillna(0)
    comp_dwell["desviacion_sigma"] = comp_dwell.apply(
        lambda r: (r["dwell_medio"] - r["media"]) / r["std"]
        if r["std"] > 0 else 0.0,
        axis=1,
    )

    anomalias_dwell_raw = comp_dwell[
        (comp_dwell["desviacion_sigma"].abs() >= 2.0) &
        (comp_dwell["n_dias"] >= 2)
    ]

    anomalias_dwell = []
    for _, row in anomalias_dwell_raw.sort_values("desviacion_sigma", key=abs, ascending=False).iterrows():
        anomalias_dwell.append({
            "zone_id": row["zone_id"],
            "hora": int(row["hour_of_day"]),
            "fecha": str(dia_eval),
            "dwell_observado_s": round(row["dwell_medio"], 1),
            "media_baseline_s": round(row["media"], 1),
            "std_baseline_s": round(row["std"], 1),
            "desviacion_sigma": round(row["desviacion_sigma"], 2),
            "tipo": "dwell_elevado" if row["desviacion_sigma"] > 0 else "dwell_reducido",
        })

    return {
        "dia_baseline_inicio": str(dias_baseline[0]),
        "dia_baseline_fin": str(dias_baseline[-1]),
        "dia_evaluacion": str(dia_eval),
        "n_anomalias_trafico": len(anomalias_trafico),
        "n_anomalias_dwell": len(anomalias_dwell),
        "anomalias_trafico": anomalias_trafico,
        "anomalias_dwell": anomalias_dwell,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MÓDULO 6: MÉTRICAS DE CALIDAD DEL STITCHING
# ─────────────────────────────────────────────────────────────────────────────

def calcular_calidad_reconstruccion(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Métricas de calidad del algoritmo de stitching:
    - Consistencia: % de trayectorias sin solapamiento temporal
    - Completitud: % que empiezan en Z_E y terminan en Z_E o Z_CK
    - Longitud media de trayectoria (zonas)
    - Distribución de gaps entre zonas consecutivas
    """
    log.info("Calculando métricas de calidad de reconstrucción …")

    personas = df["person_id"].unique()
    n_personas = len(personas)

    consistentes = 0
    completas = 0
    longitudes = []
    gaps_segundos = []

    for pid, grp in df.sort_values("journey_order").groupby("person_id"):
        grp_sorted = grp.sort_values("journey_order")
        zonas = grp_sorted["zone_id"].tolist()
        longitudes.append(len(zonas))

        # Consistencia temporal: exit_time[i] <= entry_time[i+1]
        es_consistente = True
        filas = list(grp_sorted.itertuples())
        for i in range(len(filas) - 1):
            if filas[i].exit_time > filas[i + 1].entry_time:
                es_consistente = False
                break
            gap = (filas[i + 1].entry_time - filas[i].exit_time).total_seconds()
            gaps_segundos.append(gap)
        if es_consistente:
            consistentes += 1

        # Completitud: empieza en Z_E y termina en Z_E o Z_CK
        primera = zonas[0] if zonas else ""
        ultima = zonas[-1] if zonas else ""
        if primera in ZONAS_ENTRADA and ultima in ZONAS_SALIDA:
            completas += 1

    # Distribución de gaps
    gaps_arr = np.array(gaps_segundos) if gaps_segundos else np.array([0])
    dist_gaps = {
        "0_20s_normal": int(np.sum(gaps_arr <= 20)),
        "20_60s_plausible": int(np.sum((gaps_arr > 20) & (gaps_arr <= 60))),
        "60_180s_sospechoso": int(np.sum((gaps_arr > 60) & (gaps_arr <= 180))),
        "mas_180s": int(np.sum(gaps_arr > 180)),
        "media_s": round(float(gaps_arr.mean()), 1),
        "mediana_s": round(float(np.median(gaps_arr)), 1),
        "p90_s": round(float(np.percentile(gaps_arr, 90)), 1),
    }

    return {
        "total_trayectorias": int(n_personas),
        "consistencia_pct": round(100 * consistentes / n_personas, 2) if n_personas > 0 else 0.0,
        "completitud_pct": round(100 * completas / n_personas, 2) if n_personas > 0 else 0.0,
        "longitud_media_zonas": round(np.mean(longitudes), 2) if longitudes else 0.0,
        "longitud_mediana_zonas": round(float(np.median(longitudes)), 1) if longitudes else 0.0,
        "longitud_max_zonas": int(max(longitudes)) if longitudes else 0,
        "distribucion_gaps": dist_gaps,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SERIALIZACIÓN SEGURA
# ─────────────────────────────────────────────────────────────────────────────

def _serializar(obj: Any) -> Any:
    """Convierte tipos numpy/pandas a tipos nativos Python para JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, pd.Series):
        return obj.tolist()
    raise TypeError(f"Tipo no serializable: {type(obj)}")


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def ejecutar(ruta_entrada: Path, ruta_salida: Path) -> None:
    t_inicio = time.perf_counter()

    # 1. Cargar datos
    df = cargar_journeys(ruta_entrada)

    # 2. Calcular todas las métricas
    metricas = {
        "meta": {
            "generado_en": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "fuente": str(ruta_entrada),
            "total_registros": int(len(df)),
            "total_personas": int(df["person_id"].nunique()),
            "rango_fechas": {
                "inicio": df["visit_date"].min().strftime("%Y-%m-%d"),
                "fin": df["visit_date"].max().strftime("%Y-%m-%d"),
                "n_dias": int(df["visit_date"].nunique()),
            },
        },
        "trafico": calcular_metricas_trafico(df),
        "zonas": calcular_metricas_zona(df),
        "funil": calcular_funil(df),
        "demograficos": calcular_demograficos(df),
        "anomalias": calcular_anomalias(df),
        "calidad_reconstruccion": calcular_calidad_reconstruccion(df),
    }

    # 3. Guardar JSON
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta_salida, "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2, default=_serializar)

    elapsed = time.perf_counter() - t_inicio

    # 4. Resumen en consola
    sep = "-" * 56
    print(f"\n{sep}")
    print("  ANALYTICS - RESUMEN DE EJECUCION")
    print(sep)
    print(f"  Personas analizadas      : {df['person_id'].nunique():>10,}")
    print(f"  Dias de operacion        : {df['visit_date'].nunique():>10}")
    print(f"  Registros totales        : {len(df):>10,}")
    print(f"  Anomalias de trafico     : {metricas['anomalias']['n_anomalias_trafico']:>10}")
    print(f"  Anomalias de dwell       : {metricas['anomalias']['n_anomalias_dwell']:>10}")
    print(f"  Consistencia stitching   : {metricas['calidad_reconstruccion']['consistencia_pct']:>9.1f} %")
    print(f"  Completitud trayectorias : {metricas['calidad_reconstruccion']['completitud_pct']:>9.1f} %")
    print(f"  Tasa conversion caja     : {metricas['funil']['pct_conversion']:>9.1f} %")
    print(f"  Output                   : {ruta_salida}")
    print(f"  Tiempo de ejecucion      : {elapsed:>9.1f} s")
    print(sep)

    log.info(f"metrics.json escrito correctamente en {ruta_salida}")


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retail Intelligence — Pipeline Analítico (analytics.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=project_dir / "output" / "journeys.csv",
        help="Ruta al archivo journeys.csv en la carpeta output",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=project_dir / "output" / "metrics.json",
        help="Ruta de salida para metrics.json",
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
    ejecutar(args.input, args.output)


if __name__ == "__main__":
    main()