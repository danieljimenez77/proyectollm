"""
stitcher.py — Retail Intelligence: Trajectory Reconstruction

"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# LOGGING

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Esta parte del código me muestra mensajes de logs con tiempo, basicamente me dice que pasa y cuando pasa

# CONSTANTES Y CONFIGURACION
#En esta parte me dicen que tan aceptable es el tiempo transcurrido ente eventos para determinar si pertenecen a la misma persona

# Gap thresholds (seconds)
GAP_NORMAL = 20       # 0–20 s  → continuacion esperada
GAP_PLAUSIBLE = 60    # 20–60 s → plausible, pequño penalty
GAP_SUSPICIOUS = 180  # 60–180 s → sospechoso, gran penalty
GAP_CLOSE = 180       # > 180 s → demasiado tiempo, se asume que es una persona distinta y se fuerza el cierre de la trayectoria.

# Pesos que determinan que tan compatible es un evento con una persona
W_TEMPORAL = 0.55
W_SPATIAL = 0.25
W_DEMOGRAPHIC = 0.20

# Escala de puntuación mínima para aceptar una asignación entre un evento y una trayectoria existente.
MIN_MATCH_SCORE = 0.25

# How many recent active tracks to consider (performance guard)
MAX_ACTIVE_WINDOW = 300

# Zonas plausibles del mapa de la tienda  para validar transiciones espaciales.
ENTRY_ZONES = {"Z_E1", "Z_E2"}
CHECKOUT_ZONES = {"Z_C1", "Z_C2", "Z_C3", "Z_CK"}
NAVIGATION_ZONES = {f"Z_N{i}" for i in range(1, 11)}
SECTION_ZONES = {f"Z_S{i}" for i in range(1, 8)}
ALL_ZONES = ENTRY_ZONES | CHECKOUT_ZONES | NAVIGATION_ZONES | SECTION_ZONES

# Zonas terminales que indican una salida definitiva de la tienda, si una trayectoria llega a una de estas zonas con un evento de salida, se cierra inmediatamente.
TERMINAL_ZONES = ENTRY_ZONES | {"Z_CK"}

# Posibles transiciones plausibles entre zonas, basado en el mapa de la tienda y el flujo típico de clientes.
PLAUSIBLE_TRANSITIONS: Dict[str, List[str]] = {
    # desde la entrada, los clientes suelen dirigirse a navegación o directamente a cajas
    "Z_E1": ["Z_N1", "Z_N2", "Z_N3", "Z_C1", "Z_C2"],
    "Z_E2": ["Z_N1", "Z_N2", "Z_N4", "Z_C3", "Z_CK"],
    # aqui la navegación es densa, con muchas conexiones entre zonas de navegación y secciones
    "Z_N1": ["Z_N2", "Z_N3", "Z_S1", "Z_S2", "Z_E1", "Z_E2"],
    "Z_N2": ["Z_N1", "Z_N3", "Z_N4", "Z_S2", "Z_S3"],
    "Z_N3": ["Z_N2", "Z_N4", "Z_N5", "Z_S3", "Z_S4", "Z_C1"],
    "Z_N4": ["Z_N3", "Z_N5", "Z_N6", "Z_S4", "Z_S5"],
    "Z_N5": ["Z_N4", "Z_N6", "Z_N7", "Z_S5", "Z_S6"],
    "Z_N6": ["Z_N5", "Z_N7", "Z_N8", "Z_S6", "Z_S7", "Z_C2"],
    "Z_N7": ["Z_N6", "Z_N8", "Z_N9", "Z_S7"],
    "Z_N8": ["Z_N7", "Z_N9", "Z_N10", "Z_C3"],
    "Z_N9": ["Z_N8", "Z_N10", "Z_CK"],
    "Z_N10": ["Z_N9", "Z_E2", "Z_CK"],
    # secciones conectadas principalmente a navegación, aunque algunas tienen acceso directo a cajas
    "Z_S1": ["Z_N1", "Z_N2"],
    "Z_S2": ["Z_N1", "Z_N2", "Z_N3"],
    "Z_S3": ["Z_N2", "Z_N3", "Z_N4"],
    "Z_S4": ["Z_N3", "Z_N4", "Z_N5"],
    "Z_S5": ["Z_N4", "Z_N5", "Z_N6"],
    "Z_S6": ["Z_N5", "Z_N6", "Z_N7"],
    "Z_S7": ["Z_N6", "Z_N7", "Z_N8"],
    # flujos comunes hacia salidas
    "Z_C1": ["Z_N3", "Z_C2", "Z_E1"],
    "Z_C2": ["Z_N6", "Z_C1", "Z_C3", "Z_E1"],
    "Z_C3": ["Z_N8", "Z_C2", "Z_CK", "Z_E2"],
    "Z_CK": ["Z_E2", "Z_N9", "Z_N10"],
}


# DATA CLASSES

#Unica fila o deteccion de cámara
@dataclass
class Event:
    """Represents a single camera detection event."""
    event_id: str
    timestamp: pd.Timestamp
    zone_id: str
    event_type: str          # entry | linger | exit
    duration_s: float
    gender: Optional[str]    # M | F | None
    age_range: Optional[str] # adult | senior | young | None
    visit_date: str          # YYYY-MM-DD (derived)
    hour_of_day: int         # 0–23 (derived)

#Estancia continua en una zona específica
@dataclass
class ZoneVisit:
    """One zone visit within a track (maps to one output row)."""
    zone_id: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    source_events: List[str] 

#Representa la trayectoria activa de una persona sintética, con su historial de visitas a zonas, votos demográficos acumulados, y eventos fuente asociados. Las trayectorias se mantienen abiertas mientras llegan eventos plausibles y se cierran según las reglas definidas (salida por zona terminal, gap excesivo, o flush final).
@dataclass
class Track:
    """
    Active trajectory for one synthetic person.

    Tracks are kept open while events keep arriving.
    They are closed when:
      - the person exits through a terminal zone, OR
      - the gap to the next plausible event exceeds GAP_CLOSE, OR
      - a flush sweep at the end.
    """
    person_id: str
    last_timestamp: pd.Timestamp
    current_zone: str
    current_zone_entry: pd.Timestamp
    source_events_current: List[str] = field(default_factory=list)

    # Completed zone visits
    visits: List[ZoneVisit] = field(default_factory=list)

    # Demographic voting — accumulate across all associated events
    gender_votes: Counter = field(default_factory=Counter)
    age_votes: Counter = field(default_factory=Counter)

    # Monotonically increasing counter for journey_order
    journey_order: int = 0

    # Flag — closed tracks are never matched again
    closed: bool = False

    # ── helpers ──────────────────────────────────────────────────────────────

    def dominant_gender(self) -> Optional[str]:
        if not self.gender_votes:
            return None
        return self.gender_votes.most_common(1)[0][0]

    def dominant_age(self) -> Optional[str]:
        if not self.age_votes:
            return None
        return self.age_votes.most_common(1)[0][0]

    def seal_current_zone(self, exit_time: pd.Timestamp) -> None:
        """Finalise the current zone visit and append it to visits list."""
        # Only seal if there are source events (guard against double-seal)
        if not self.source_events_current:
            return
        dwell = max(0.0, (exit_time - self.current_zone_entry).total_seconds())
        self.visits.append(ZoneVisit(
            zone_id=self.current_zone,
            entry_time=self.current_zone_entry,
            exit_time=exit_time,
            source_events=list(self.source_events_current),
        ))
        self.source_events_current = []

    def advance_zone(self, event: Event) -> None:
        """Seal current zone and move to a new one."""
        # The event timestamp marks the entry into the *new* zone.
        # The exit from the old zone is implicitly now.
        self.seal_current_zone(event.timestamp)
        self.current_zone = event.zone_id
        self.current_zone_entry = event.timestamp
        self.journey_order += 1
        self.source_events_current = [event.event_id]
        self.last_timestamp = event.timestamp
        # Accumulate demographics
        if event.gender:
            self.gender_votes[event.gender] += 1
        if event.age_range:
            self.age_votes[event.age_range] += 1

    def absorb_same_zone(self, event: Event) -> None:
        """Absorb a linger / repeat / exit event in the same zone."""
        self.source_events_current.append(event.event_id)
        self.last_timestamp = event.timestamp
        # If this is an exit, update the zone's effective exit time by
        # storing it so seal_current_zone uses the right timestamp.
        # We do this by updating last_timestamp (used by close/sweep).
        if event.duration_s > 0:
            # linger event — advance exit time by duration
            candidate_exit = event.timestamp + pd.Timedelta(seconds=event.duration_s)
            if candidate_exit > self.last_timestamp:
                self.last_timestamp = candidate_exit
        if event.gender:
            self.gender_votes[event.gender] += 1
        if event.age_range:
            self.age_votes[event.age_range] += 1

    def close(self, close_time: pd.Timestamp) -> None:
        """Finalise the track — seal whatever zone is still open."""
        self.seal_current_zone(close_time)
        self.closed = True


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_events(path: Path) -> List[Event]:
    """
    Load and parse events.csv.
    Sorts by timestamp ascending.
    Handles missing / unknown demographic values gracefully.
    """
    log.info(f"Loading events from {path} …")
    df = pd.read_csv(path, dtype=str)

    # Read the raw CSV and verify it contains the expected event schema.
    # If the file is an aggregated count table, convert it to a synthetic
    # event-like representation so the rest of the pipeline can process it.
    required = {"event_id", "timestamp", "zone_id", "event_type", "duration_s", "gender", "age_range"}
    missing = required - set(df.columns)

    if missing:
        if set(df.columns) == {"timestamp", "event_id"}:
            log.info("Detected aggregated count CSV format; converting counts into synthetic events.")
            df = df.rename(columns={"event_id": "count"})
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df["event_id"] = df["timestamp"].dt.strftime("count_%Y%m%d%H%M%S")
            df["zone_id"] = "Z_UNK"
            df["event_type"] = "linger"
            df["duration_s"] = pd.to_numeric(df["count"], errors="coerce").fillna(0)
            df["gender"] = None
            df["age_range"] = None
            df = df[["event_id", "timestamp", "zone_id", "event_type", "duration_s", "gender", "age_range"]]
            missing = set()

    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce").fillna(0)

    # Normalise demographics — treat unknown/empty as None
    def clean_cat(val: str, valid: set) -> Optional[str]:
        """Return the original value if it's in the valid set (case-insensitive), else None."""
        if not isinstance(val, str) or not val.strip():
            return None
        stripped = val.strip()
        if stripped.upper() in {"NAN", "UNKNOWN", "N/A", "NONE"}:
            return None
        valid_upper = {v.upper() for v in valid}
        if stripped.upper() in valid_upper:
            # Return the canonical form from the valid set
            for v in valid:
                if v.upper() == stripped.upper():
                    return v
        return None

    valid_genders = {"M", "F"}
    # All age_range values documented in the assignment spec
    valid_ages = {"child", "teenager", "young_adult", "adult", "middle_aged", "senior"}
    df["gender"] = df["gender"].apply(lambda x: clean_cat(x, valid_genders))
    df["age_range"] = df["age_range"].apply(lambda x: clean_cat(x, valid_ages))

    df = df.sort_values("timestamp").reset_index(drop=True)

    events: List[Event] = []
    for row in df.itertuples(index=False):
        ts: pd.Timestamp = row.timestamp
        events.append(Event(
            event_id=row.event_id,
            timestamp=ts,
            zone_id=row.zone_id,
            event_type=row.event_type,
            duration_s=float(row.duration_s),
            gender=row.gender,
            age_range=row.age_range,
            visit_date=ts.strftime("%Y-%m-%d"),
            hour_of_day=ts.hour,
        ))

    log.info(f"Loaded {len(events):,} events spanning "
             f"{events[0].timestamp} → {events[-1].timestamp}")
    return events


# ─────────────────────────────────────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────────────────────────────────────
# These functions compute the matching quality between a candidate event
# and an existing track using temporal, spatial, and demographic heuristics.

def temporal_score(gap_s: float) -> float:
    """
    Score ∈ [0, 1] based on gap between track's last timestamp and
    the candidate event's timestamp.

    Gap bands follow dataset-specific thresholds.
    """
    if gap_s < 0:
        # Event is before the track's last timestamp → impossible
        return 0.0
    if gap_s <= GAP_NORMAL:
        return 1.0
    if gap_s <= GAP_PLAUSIBLE:
        # Linear decay from 1.0 to 0.6
        return 1.0 - 0.4 * (gap_s - GAP_NORMAL) / (GAP_PLAUSIBLE - GAP_NORMAL)
    if gap_s <= GAP_SUSPICIOUS:
        # Linear decay from 0.6 to 0.1
        return 0.6 - 0.5 * (gap_s - GAP_PLAUSIBLE) / (GAP_SUSPICIOUS - GAP_PLAUSIBLE)
    # Beyond GAP_CLOSE → never matched (caller checks first)
    return 0.0


def spatial_score(from_zone: str, to_zone: str) -> float:
    """
    Score ∈ [0, 1] based on spatial plausibility of the zone transition.

    Same zone   → 0.85 (linger / repeated detection)
    Adjacent    → 1.00
    Unlisted    → 0.50 (neutral, store is not fully mapped)
    """
    if from_zone == to_zone:
        return 0.85
    neighbors = PLAUSIBLE_TRANSITIONS.get(from_zone, [])
    if to_zone in neighbors:
        return 1.0
    # Check reverse — adjacency is roughly symmetric
    rev_neighbors = PLAUSIBLE_TRANSITIONS.get(to_zone, [])
    if from_zone in rev_neighbors:
        return 0.90
    return 0.50  # unknown transition — neutral, not impossible


def demographic_score(
    track: Track,
    event: Event,
) -> float:
    """
    Soft demographic score ∈ [0.6, 1.0].

    Bonus for matching, soft penalty for mismatch.
    Never zero — demographics are noisy (~8 % gender error, ~12 % age error).
    """
    score = 1.0
    dom_gender = track.dominant_gender()
    dom_age = track.dominant_age()

    if event.gender and dom_gender:
        if event.gender == dom_gender:
            score += 0.10  # bonus
        else:
            score -= 0.20  # soft penalty

    if event.age_range and dom_age:
        if event.age_range == dom_age:
            score += 0.05
        else:
            score -= 0.15

    return max(0.60, min(1.0, score))


def match_score(track: Track, event: Event) -> float:
    """
    Composite match score ∈ [0, 1].

    Weighted combination of temporal, spatial, and demographic sub-scores.
    Returns 0.0 immediately if the event predates the track (hard constraint).
    """
    gap_s = (event.timestamp - track.last_timestamp).total_seconds()

    # Hard temporal consistency — never allow out-of-order assignment
    if gap_s < 0:
        return 0.0

    # Hard gap — track must be closed, not matched
    if gap_s > GAP_CLOSE:
        return 0.0

    t_score = temporal_score(gap_s)
    s_score = spatial_score(track.current_zone, event.zone_id)
    d_score = demographic_score(track, event)

    return W_TEMPORAL * t_score + W_SPATIAL * s_score + W_DEMOGRAPHIC * d_score


# ─────────────────────────────────────────────────────────────────────────────
# TRACK MANAGEMENT
# ─────────────────────────────────────────────────────────────────────────────

class TrackManager:
    """
    Manages the lifecycle of all active and closed tracks.

    Implements a sliding-window optimisation: only the most recently
    active tracks are considered as match candidates, preventing O(n²)
    global comparisons.
    """

    def __init__(self) -> None:
        self.active: List[Track] = []
        self.closed: List[Track] = []
        self._person_counter: int = 0
        self._assigned_event_ids: set = set()
        self._gap_log: List[float] = []  # for metrics

    # ── person ID factory ────────────────────────────────────────────────────

    def _new_person_id(self) -> str:
        self._person_counter += 1
        return f"P_{self._person_counter:06d}"

    # ── track creation ───────────────────────────────────────────────────────

    def start_track(self, event: Event) -> Track:
        """Spawn a brand-new track from an unmatched event."""
        track = Track(
            person_id=self._new_person_id(),
            last_timestamp=event.timestamp,
            current_zone=event.zone_id,
            current_zone_entry=event.timestamp,
            source_events_current=[event.event_id],
        )
        if event.gender:
            track.gender_votes[event.gender] += 1
        if event.age_range:
            track.age_votes[event.age_range] += 1

        self.active.append(track)
        self._assigned_event_ids.add(event.event_id)
        return track

    # ── candidate selection (performance guard) ──────────────────────────────

    def _candidate_tracks(self, event: Event) -> List[Track]:
        """
        Return active tracks eligible for matching.
        Restrict window to MAX_ACTIVE_WINDOW most recent to avoid O(n²).
        """
        recent = self.active[-MAX_ACTIVE_WINDOW:]
        cutoff = event.timestamp - pd.Timedelta(seconds=GAP_CLOSE)
        # Only tracks whose last event is within the close window
        return [t for t in recent if t.last_timestamp >= cutoff]

    # ── main association step ─────────────────────────────────────────────────

    def assign(self, event: Event) -> None:
        """
        Try to match an event to an existing track.
        If no candidate scores above MIN_MATCH_SCORE, start a new track.
        """
        candidates = self._candidate_tracks(event)

        # Evaluate each candidate track and find the best plausible match.
        best_track: Optional[Track] = None
        best_score: float = MIN_MATCH_SCORE  # minimum to accept

        for track in candidates:
            score = match_score(track, event)
            if score > best_score:
                best_score = score
                best_track = track

        if best_track is not None:
            # Record gap for metrics
            gap_s = (event.timestamp - best_track.last_timestamp).total_seconds()
            self._gap_log.append(gap_s)

            if event.zone_id == best_track.current_zone:
                best_track.absorb_same_zone(event)
            else:
                best_track.advance_zone(event)

            # Close naturally if we arrived at a terminal zone on an exit event.
            # advance_zone already sealed the previous zone and opened the new one,
            # so we just need to seal the current (terminal) zone now.
            if event.zone_id in TERMINAL_ZONES and event.event_type == "exit":
                best_track.seal_current_zone(event.timestamp)
                best_track.closed = True
                self.active.remove(best_track)
                self.closed.append(best_track)
        else:
            # No suitable match → new person
            self.start_track(event)

        self._assigned_event_ids.add(event.event_id)

    # ── periodic sweep ────────────────────────────────────────────────────────

    def sweep_expired(self, current_ts: pd.Timestamp) -> None:
        """
        Close tracks whose last event is older than GAP_CLOSE.
        Called periodically during processing to bound memory.
        """
        still_active: List[Track] = []
        for track in self.active:
            gap = (current_ts - track.last_timestamp).total_seconds()
            if gap > GAP_CLOSE:
                # Close using the track's own last timestamp as the exit moment
                track.close(track.last_timestamp)
                self.closed.append(track)
            else:
                still_active.append(track)
        self.active = still_active

    def flush_all(self, final_ts: pd.Timestamp) -> None:
        """Close every remaining active track at end of stream."""
        for track in self.active:
            if not track.closed:
                track.close(track.last_timestamp)
                self.closed.append(track)
        self.active = []


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_journeys(tracks: List[Track], output_path: Path) -> int:
    """
    Write journeys.csv — one row per zone visit per person.
    Returns total rows written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    # Define CSV output columns and the order in which they appear.
    fieldnames = [
        "person_id", "journey_order", "zone_id",
        "entry_time", "exit_time", "dwell_s",
        "gender", "age_range", "visit_date", "hour_of_day",
        "source_events",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for track in tracks:
            gender = track.dominant_gender()
            age = track.dominant_age()
            for order, visit in enumerate(track.visits, start=1):
                dwell = max(0.0, (visit.exit_time - visit.entry_time).total_seconds())
                writer.writerow({
                    "person_id": track.person_id,
                    "journey_order": order,
                    "zone_id": visit.zone_id,
                    "entry_time": visit.entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "exit_time": visit.exit_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "dwell_s": round(dwell, 1),
                    "gender": gender or "",
                    "age_range": age or "",
                    "visit_date": visit.entry_time.strftime("%Y-%m-%d"),
                    "hour_of_day": visit.entry_time.hour,
                    "source_events": ";".join(visit.source_events),
                })
                rows_written += 1

    return rows_written


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
# Build and display summary statistics after the reconstruction pipeline finishes.

def print_metrics(
    manager: TrackManager,
    total_events: int,
    elapsed: float,
    output_rows: int,
) -> None:
    """Print a structured summary to stdout."""
    all_tracks = manager.closed  # active is empty after flush
    n_tracks = len(all_tracks)
    n_assigned = len(manager._assigned_event_ids)
    coverage = 100 * n_assigned / total_events if total_events else 0
    journey_lengths = [len(t.visits) for t in all_tracks]
    avg_len = sum(journey_lengths) / len(journey_lengths) if journey_lengths else 0

    gaps = manager._gap_log
    gap_bands = {
        "0-20 s (normal)": sum(1 for g in gaps if g <= 20),
        "20-60 s (plausible)": sum(1 for g in gaps if 20 < g <= 60),
        "60-180 s (suspicious)": sum(1 for g in gaps if 60 < g <= 180),
    }

    sep = "-" * 52
    print(f"\n{sep}")
    print("  TRAJECTORY RECONSTRUCTION - SUMMARY")
    print(sep)
    print(f"  Total events processed   : {total_events:>10,}")
    print(f"  Events assigned          : {n_assigned:>10,}")
    print(f"  Coverage                 : {coverage:>9.1f} %")
    print(f"  Tracks (persons) created : {n_tracks:>10,}")
    print(f"  Output rows written      : {output_rows:>10,}")
    print(f"  Avg journey length (zones): {avg_len:>9.1f}")
    print()
    print("  Gap distribution (matched pairs):")
    for band, count in gap_bands.items():
        pct = 100 * count / len(gaps) if gaps else 0
        print(f"    {band:<30} {count:>7,}  ({pct:.1f} %)")
    print()
    print(f"  Total execution time     : {elapsed:>9.1f} s")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
# Orchestrates the full workflow: load data, associate events into tracks,
# close stale tracks, export results, and print summary metrics.

def run(input_path: Path, output_path: Path) -> None:
    t_start = time.perf_counter()

    # 1. Load & sort events
    events = load_events(input_path)
    total_events = len(events)

    # 2. Initialise track manager
    manager = TrackManager()

    # 3. Process events in chronological order
    log.info("Starting track association …")
    SWEEP_INTERVAL = 5_000  # sweep expired tracks every N events

    for i, event in enumerate(events):
        manager.assign(event)

        # Periodic sweep to close expired tracks and reclaim memory
        if (i + 1) % SWEEP_INTERVAL == 0:
            manager.sweep_expired(event.timestamp)
            if (i + 1) % 50_000 == 0:
                log.info(
                    f"  Processed {i + 1:,} / {total_events:,} events | "
                    f"active tracks: {len(manager.active):,}"
                )

    # 4. Flush remaining open tracks
    manager.flush_all(events[-1].timestamp)
    log.info(f"Track association complete. "
             f"{len(manager.closed):,} tracks finalised.")

    # 5. Export
    log.info(f"Writing journeys to {output_path} …")
    output_rows = export_journeys(manager.closed, output_path)
    log.info(f"Wrote {output_rows:,} rows.")

    # 6. Metrics
    elapsed = time.perf_counter() - t_start
    print_metrics(manager, total_events, elapsed, output_rows)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
# Parse command-line arguments, defaulting to the specified source CSV and
# saving output in the same directory when no explicit output path is given.

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retail Intelligence — Trajectory Reconstruction (stitcher.py)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path(r"C:/Users/danie/OneDrive/Escritorio/Proyecto LLM/conteo_eventos_por_minuto.csv"),
        help="Path to input events CSV file.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Path for the output journeys CSV file. If omitted, saves to the same folder as the input file.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()
    if args.output is None:
        # Default output directory: proyecto_llm/output/journeys.csv
        output_dir = Path(__file__).parent.parent / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        args.output = output_dir / "journeys.csv"
    return args


def main() -> None:
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    run(args.input, args.output)


if __name__ == "__main__":
    main()