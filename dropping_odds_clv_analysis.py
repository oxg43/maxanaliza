#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
 DROPPING ODDS → CLV ANALYSIS  ·  End-to-end pipeline
 Author: Auto-generated quant pipeline
 Data:   Scraped 1X2 odds snapshots  (2026-02-07 → 2026-02-11)
═══════════════════════════════════════════════════════════════════════════════

Pokretanje:
    python dropping_odds_clv_analysis.py

Očekuje:
    - Folder sa *.csv fajlovima (semicolon-separated)
      ILI movement_log.csv (konsolidirani)
    - Struktura: scraped_at;kick_off;country;league;home;away;
                 odds_1;odds_x;odds_2;score;status

Izlazi:
    - output/policy_performance.csv
    - output/*.png  (svi grafovi pojedinačno)
    - Executive summary na stdout

LIMITATIONS (poznate unaprijed):
    - Nema eksplicitnog match_date stupca → deriviran iz scraped_at heuristikom.
    - Samo jedan izvor kvota → nema steam/sharp reference, nema best-price.
    - 5 dana podataka → mali uzorak za walk-forward; svaki CI treba čitati oprezno.
    - kick_off je HH:MM bez timezone info → pretpostavka UTC-konzistentno sa scraped_at.
"""

import os, sys, glob, hashlib, warnings, textwrap
from pathlib import Path
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd

# ── matplotlib setup (Agg backend za headless) ──────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
except AttributeError:
    pass  # older pandas

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
DATA_DIR   = Path(__file__).parent
OUTPUT_DIR = DATA_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

MIN_N_SEGMENT    = 30      # Minimum N za izvlačenje zaključka (LOW N flag)
BOOTSTRAP_ITER   = 1000
TRAIN_FRAC       = 0.70    # Walk-forward split
RANDOM_SEED      = 42
np.random.seed(RANDOM_SEED)

# Boje za grafove
CLR_POS  = "#00e676"   # zelena
CLR_NEG  = "#ff1744"   # crvena
CLR_NEUT = "#ffd740"   # žuta
BG_DARK  = "#121212"   # crna pozadina

# ── Stil grafova: crna pozadina ──────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":   BG_DARK,
    "axes.facecolor":     BG_DARK,
    "axes.edgecolor":     "#444444",
    "axes.labelcolor":    "white",
    "text.color":         "white",
    "xtick.color":        "white",
    "ytick.color":        "white",
    "grid.color":         "#333333",
    "legend.facecolor":   "#1e1e1e",
    "legend.edgecolor":   "#444444",
    "legend.labelcolor":  "white",
    "savefig.facecolor":  BG_DARK,
    "savefig.dpi":        150,
    "font.size":          11,
})


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 0 ·  SETUP I KONTROLA KVALITETE
# ═══════════════════════════════════════════════════════════════════════════

def load_data(data_dir: Path) -> pd.DataFrame:
    """Učitaj sve CSV-ove iz data_dir.  Prioritet: movement_log.csv ako postoji."""

    log_path = data_dir / "movement_log.csv"
    if log_path.exists():
        print(f"[LOAD] Čitam movement_log.csv …")
        df = pd.read_csv(log_path, sep=";", low_memory=False)
        # movement_log ima 'cycle' stupac; CSV-ovi ga nemaju
        if "cycle" not in df.columns:
            df["cycle"] = 0
        print(f"       → {len(df):,} redova")
        return df

    # Fallback: učitaj sve pojedinačne CSV-ove
    files = sorted(glob.glob(str(data_dir / "*.csv")))
    files = [f for f in files if "movement_log" not in f
             and "policy_performance" not in f]
    if not files:
        sys.exit("[ERROR] Nema CSV fajlova u " + str(data_dir))

    print(f"[LOAD] Čitam {len(files)} CSV fajlova …")
    frames = []
    for fp in files:
        tmp = pd.read_csv(fp, sep=";", low_memory=False)
        # Izvuci cycle iz imena fajla
        fname = Path(fp).stem
        cyc_part = fname.split("_cycle")
        tmp["cycle"] = int(cyc_part[1]) if len(cyc_part) > 1 else 0
        frames.append(tmp)
    df = pd.concat(frames, ignore_index=True)
    print(f"       → {len(df):,} redova iz {len(files)} fajlova")
    return df


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizir tipove: timestamps, float kvote, status string."""
    df["scraped_at"] = pd.to_datetime(df["scraped_at"], errors="coerce")

    for col in ["odds_1", "odds_x", "odds_2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["kick_off"] = df["kick_off"].astype(str).str.strip()
    df["score"]    = df["score"].astype(str).str.strip()

    for col in ["country", "league", "home", "away"]:
        df[col] = df[col].astype(str).str.strip()

    return df


def compute_match_id(row):
    """Deterministički match_id = MD5(country|league|match_date|kick_off|home|away)."""
    raw = "|".join([
        str(row["country"]), str(row["league"]),
        str(row["match_date"]), str(row["kick_off"]),
        str(row["home"]), str(row["away"])
    ])
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def infer_match_date_and_kickoff(df: pd.DataFrame) -> pd.DataFrame:
    """
    Inferira match_date iz scraped_at + kick_off heuristikom.

    LIMITATION: Nema eksplicitnog match_date stupca.
    Heuristika:
      - Za svaku grupu (country, league, home, away, kick_off):
        - Ako postoji 'finished' status: match_date = datum prvog finished snapshota
          AKO je kick_off sat > sat scrape-a → match_date = dan prije
        - Ako je samo 'upcoming': match_date se estimira iz zadnjeg scrape-a

    kickoff_dt = match_date + kick_off (HH:MM)
    """
    print("[QC]   Inferiram match_date iz scrape pattern-a …")

    # Pre-compute kick_off components
    df["_ko_hour"] = df["kick_off"].str.split(":").str[0].astype(float, errors="ignore")
    df["_ko_min"]  = df["kick_off"].str.split(":").str[1].astype(float, errors="ignore")

    # Convert NaN ko hours
    df["_ko_hour"] = pd.to_numeric(df["_ko_hour"], errors="coerce").fillna(0).astype(int)
    df["_ko_min"]  = pd.to_numeric(df["_ko_min"], errors="coerce").fillna(0).astype(int)

    df["_scrape_date"] = df["scraped_at"].dt.normalize()

    # Group key
    gk = ["country", "league", "home", "away", "kick_off"]

    match_dates = {}
    for keys, grp in df.groupby(gk):
        finished = grp[grp["status"] == "finished"]
        upcoming = grp[grp["status"] == "upcoming"]
        ko_h = int(grp["_ko_hour"].iloc[0])

        if len(finished) > 0:
            first_fin = finished["scraped_at"].min()
            # Ako je KO sat > sat scrape-a (npr. match 22:00 scrape 02:00 sljedećeg dana)
            if ko_h > first_fin.hour + 2:
                md = first_fin.normalize() - pd.Timedelta(days=1)
            else:
                md = first_fin.normalize()
        elif len(upcoming) > 0:
            latest = upcoming["scraped_at"].max()
            if ko_h < latest.hour - 1:
                md = latest.normalize() + pd.Timedelta(days=1)
            else:
                md = latest.normalize()
        else:
            md = grp["_scrape_date"].iloc[0]

        match_dates[keys] = md

    # Map back
    df["_gk"] = list(zip(*[df[c] for c in gk]))
    df["match_date"] = df["_gk"].map(match_dates)
    df["match_date"] = pd.to_datetime(df["match_date"])

    # kickoff_dt
    df["kickoff_dt"] = df["match_date"] + pd.to_timedelta(
        df["_ko_hour"] * 3600 + df["_ko_min"] * 60, unit="s"
    )

    # minutes_to_ko
    df["minutes_to_ko"] = (df["kickoff_dt"] - df["scraped_at"]).dt.total_seconds() / 60.0

    # match_id
    df["match_id"] = df.apply(compute_match_id, axis=1)

    # Cleanup temp columns
    df.drop(columns=["_ko_hour", "_ko_min", "_scrape_date", "_gk"], inplace=True)

    return df


def dedupe_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    """Dedupe: isti match_id + scraped_at duplici → drop."""
    before = len(df)
    df = df.drop_duplicates(subset=["match_id", "scraped_at"], keep="first")
    after = len(df)
    if before > after:
        print(f"[QC]   Removed {before - after:,} duplicate snapshots")
    return df


def data_coverage_report(df: pd.DataFrame):
    """Ispis: broj snapshotova po matchu, distribucija."""
    upcoming = df[df["status"] == "upcoming"]
    snap_counts = upcoming.groupby("match_id").size()
    n_matches = snap_counts.shape[0]
    print(f"\n[QC]   DATA COVERAGE REPORT")
    print(f"       Total snapshots:          {len(df):,}")
    print(f"       Unique matches (all):     {df['match_id'].nunique():,}")
    print(f"       Matches with upcoming:    {n_matches:,}")
    if n_matches > 0:
        print(f"       Snapshots/match (median): {snap_counts.median():.0f}")
        print(f"       Snapshots/match (min):    {snap_counts.min()}")
        print(f"       Snapshots/match (max):    {snap_counts.max()}")
        print(f"       Snapshots/match (mean):   {snap_counts.mean():.1f}")
    print(f"       Date range:               "
          f"{df['scraped_at'].min().date()} → {df['scraped_at'].max().date()}")
    print(f"       Leagues:                  {df['league'].nunique()}")
    print()


def no_lookahead_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Potvrdi da su prematch snapshotovi prije KO; izbaci post-KO iz prematch seta."""
    pre_len = len(df)
    # Označi prematch flag: scraped_at < kickoff_dt
    df["is_prematch"] = df["scraped_at"] < df["kickoff_dt"]

    # Post-KO snapshotovi sa status=upcoming → anomalija (rijetko)
    post_ko_upcoming = df[(~df["is_prematch"]) & (df["status"] == "upcoming")]
    if len(post_ko_upcoming) > 0:
        print(f"[QC]   WARN: {len(post_ko_upcoming)} upcoming snapshots AFTER kickoff_dt → prebacujem u post-match")
        df.loc[post_ko_upcoming.index, "is_prematch"] = False

    n_prematch = df["is_prematch"].sum()
    print(f"[QC]   No-lookahead audit: {n_prematch:,} prematch / "
          f"{len(df) - n_prematch:,} post-KO snapshots")
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 1 ·  ČIŠĆENJE I VALIDACIJE
# ═══════════════════════════════════════════════════════════════════════════

def parse_outcome(score_str):
    """score 'H-A' → '1','X','2' ili NaN."""
    if not isinstance(score_str, str) or "-" not in score_str:
        return np.nan
    try:
        parts = score_str.split("-")
        h, a = int(parts[0].strip()), int(parts[1].strip())
    except (ValueError, IndexError):
        return np.nan
    if h > a:
        return "1"
    elif h == a:
        return "X"
    else:
        return "2"


def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    """Filtriranje anomalija, validacija kvota, outcome parsing."""
    print("[CLEAN] Čišćenje i validacija …")

    # ── outcome iz score-a ───────────────────────────────────────────────
    df["outcome"] = df["score"].apply(parse_outcome)

    # ── Anomalije u kvotama ──────────────────────────────────────────────
    odds_cols = ["odds_1", "odds_x", "odds_2"]
    for c in odds_cols:
        bad = df[c].isna() | (df[c] <= 1.0)
        n_bad = bad.sum()
        if n_bad > 0:
            print(f"       {c}: {n_bad:,} invalid (<=1.0 or NaN)")

    # Drop rows where ALL three odds are invalid (no useful line)
    all_bad = df[odds_cols].isna().all(axis=1) | (df[odds_cols] <= 1.0).all(axis=1)
    df = df[~all_bad].copy()

    # ── Filtriraj matches za evaluaciju: trebaju finished + valid score ──
    finished_matches = df[df["status"] == "finished"]["match_id"].unique()
    has_outcome = df[df["outcome"].notna()]["match_id"].unique()
    eval_matches = set(finished_matches) & set(has_outcome)

    # Matches sa prematch data (upcoming snapshots)
    has_upcoming = df[(df["status"] == "upcoming") & df["is_prematch"]]["match_id"].unique()
    analyzable = eval_matches & set(has_upcoming)

    print(f"       Matches total:            {df['match_id'].nunique():,}")
    print(f"       Matches finished+score:   {len(eval_matches):,}")
    print(f"       Matches with prematch:    {len(has_upcoming):,}")
    print(f"       Matches ANALYZABLE:       {len(analyzable):,}")
    print(f"       (prematch data + result)")

    df["is_analyzable"] = df["match_id"].isin(analyzable)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 2 ·  BASELINE: MARKET INFORMATION
# ═══════════════════════════════════════════════════════════════════════════

def compute_implied_probs(odds_1, odds_x, odds_2):
    """Izračunaj implied prob + vig-removed fair prob. Vektorski."""
    ip1 = 1.0 / odds_1
    ipx = 1.0 / odds_x
    ip2 = 1.0 / odds_2
    margin = ip1 + ipx + ip2
    fp1 = ip1 / margin
    fpx = ipx / margin
    fp2 = ip2 / margin
    return ip1, ipx, ip2, fp1, fpx, fp2, margin


def build_opening_closing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Za svaki match_id izračunaj opening i closing kvote.

    opening = prvi prematch snapshot
    closing = zadnji prematch snapshot (scraped_at < kickoff_dt)
    Fallback: ako postoji snapshot u zadnjih 5 min prije KO, koristi avg.
    """
    print("[BASE] Računam opening/closing linije …")

    prematch = df[(df["is_prematch"]) & (df["status"] == "upcoming")].copy()
    prematch = prematch.sort_values(["match_id", "scraped_at"])

    # Opening: prvi snapshot
    opening = prematch.groupby("match_id").first()[["odds_1", "odds_x", "odds_2"]].rename(
        columns={"odds_1": "open_1", "odds_x": "open_x", "odds_2": "open_2"}
    )

    # Closing: zadnji prematch snapshot
    closing = prematch.groupby("match_id").last()[["odds_1", "odds_x", "odds_2", "minutes_to_ko"]].rename(
        columns={"odds_1": "close_1", "odds_x": "close_x", "odds_2": "close_2",
                 "minutes_to_ko": "close_minutes_to_ko"}
    )

    oc = opening.join(closing, how="inner")

    # Fair probs
    for prefix, o1, ox, o2 in [("open", "open_1", "open_x", "open_2"),
                                 ("close", "close_1", "close_x", "close_2")]:
        ip1, ipx, ip2, fp1, fpx, fp2, margin = compute_implied_probs(
            oc[o1], oc[ox], oc[o2]
        )
        oc[f"{prefix}_fp1"] = fp1
        oc[f"{prefix}_fpx"] = fpx
        oc[f"{prefix}_fp2"] = fp2
        oc[f"{prefix}_margin"] = margin

    # Outcome per match (from first finished row)
    outcomes = df[df["outcome"].notna()].groupby("match_id")["outcome"].first()
    oc = oc.join(outcomes, how="left")

    # match_date per match
    match_dates = df.groupby("match_id")["match_date"].first()
    oc = oc.join(match_dates, how="left")

    # Meta info
    meta_cols = ["country", "league", "home", "away", "kick_off", "kickoff_dt"]
    meta = df.groupby("match_id")[meta_cols].first()
    oc = oc.join(meta, how="left")

    print(f"       Opening/closing computed for {len(oc):,} matches")
    return oc


def baseline_evaluation(oc: pd.DataFrame):
    """
    Usporedi opening vs closing kao prediktor ishoda.
    Brier score i logloss (one-vs-rest averaged).
    """
    print("\n[BASE] ═══ BASELINE: Market Information ═══")

    eval_df = oc.dropna(subset=["outcome"]).copy()
    if len(eval_df) < 10:
        print("       SKIP: premalo matcheva za baseline evaluaciju")
        return

    results = {}
    for stage, fp_cols in [("opening", ["open_fp1", "open_fpx", "open_fp2"]),
                           ("closing", ["close_fp1", "close_fpx", "close_fp2"])]:
        probs = eval_df[fp_cols].values  # Nx3
        # Actual outcome one-hot
        actual = np.zeros_like(probs)
        for i, out in enumerate(eval_df["outcome"].values):
            if out == "1":
                actual[i, 0] = 1
            elif out == "X":
                actual[i, 1] = 1
            elif out == "2":
                actual[i, 2] = 1

        # Brier score (multiclass)
        brier = np.mean(np.sum((probs - actual) ** 2, axis=1))

        # Log-loss (clipped)
        eps = 1e-10
        probs_c = np.clip(probs, eps, 1 - eps)
        logloss = -np.mean(np.sum(actual * np.log(probs_c), axis=1))

        results[stage] = {"brier": brier, "logloss": logloss, "N": len(eval_df)}
        print(f"       {stage:8s}  Brier={brier:.4f}  LogLoss={logloss:.4f}  N={len(eval_df)}")

    # Poboljšanje closing nad opening
    if "opening" in results and "closing" in results:
        b_imp = results["opening"]["brier"] - results["closing"]["brier"]
        l_imp = results["opening"]["logloss"] - results["closing"]["logloss"]
        print(f"       Closing improvement: Brier Δ={b_imp:+.4f}  LogLoss Δ={l_imp:+.4f}")
        if b_imp > 0:
            print("       → Closing linije su BOLJI prediktor ishoda (očekivano).")
        else:
            print("       → Closing linije nisu superiornije (možda premalo movement-a).")
    print()


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 3 ·  FEATURE ENGINEERING ZA MOVEMENT
# ═══════════════════════════════════════════════════════════════════════════

def build_movement_features(df: pd.DataFrame, oc: pd.DataFrame) -> pd.DataFrame:
    """
    Po match_id i za svaki snapshot, feature-ovi:
      drop_from_open, drop_last_60, drop_last_30,
      volatility_last_60, change_count_last_60, retrace_after_drop
    Za svaki od 3 ishoda (1/X/2).
    """
    print("[FEAT] Feature engineering za movement …")

    prematch = df[(df["is_prematch"]) & (df["status"] == "upcoming")].copy()
    prematch = prematch.sort_values(["match_id", "scraped_at"]).reset_index(drop=True)

    # Dodaj opening odds
    for side in ["1", "x", "2"]:
        prematch = prematch.merge(
            oc[[f"open_{side}"]].rename(columns={f"open_{side}": f"_open_{side}"}),
            left_on="match_id", right_index=True, how="left"
        )

    sides = ["1", "x", "2"]
    feat_records = []

    for mid, grp in prematch.groupby("match_id"):
        grp = grp.sort_values("scraped_at").reset_index(drop=True)
        if len(grp) < 2:
            continue

        for side in sides:
            odds_col = f"odds_{side}"
            open_col = f"_open_{side}"

            odds_arr = grp[odds_col].values.astype(float)
            open_val = grp[open_col].values[0]
            times    = grp["scraped_at"].values  # datetime64
            m2ko     = grp["minutes_to_ko"].values

            if np.isnan(open_val) or open_val <= 1.0:
                continue

            ln_odds = np.log(np.clip(odds_arr, 1.001, None))

            for i in range(len(grp)):
                current_odds = odds_arr[i]
                if np.isnan(current_odds) or current_odds <= 1.0:
                    continue

                # ── drop_from_open ───────────────────────────────────
                drop_from_open = (current_odds - open_val) / open_val

                # ── Window: last 60 min, last 30 min ─────────────────
                t_now = times[i]
                mask_60 = (times[:i+1] >= t_now - np.timedelta64(60, "m"))
                mask_30 = (times[:i+1] >= t_now - np.timedelta64(30, "m"))

                idx_60 = np.where(mask_60)[0]
                idx_30 = np.where(mask_30)[0]

                # drop_last_60
                if len(idx_60) >= 2:
                    drop_last_60 = (current_odds - odds_arr[idx_60[0]]) / odds_arr[idx_60[0]]
                else:
                    drop_last_60 = 0.0

                # drop_last_30
                if len(idx_30) >= 2:
                    drop_last_30 = (current_odds - odds_arr[idx_30[0]]) / odds_arr[idx_30[0]]
                else:
                    drop_last_30 = 0.0

                # volatility_last_60
                if len(idx_60) >= 2:
                    volatility_last_60 = np.std(ln_odds[idx_60])
                else:
                    volatility_last_60 = 0.0

                # change_count_last_60
                if len(idx_60) >= 2:
                    changes = np.abs(np.diff(odds_arr[idx_60]))
                    change_count_last_60 = np.sum(changes > 0.001)
                else:
                    change_count_last_60 = 0

                # retrace_after_drop: koliko se kvota vratila od local min u zadnjih 60 min
                if len(idx_60) >= 2:
                    local_min = np.min(odds_arr[idx_60])
                    if local_min < odds_arr[idx_60[0]]:
                        retrace = (current_odds - local_min) / (odds_arr[idx_60[0]] - local_min + 1e-10)
                    else:
                        retrace = 0.0
                else:
                    retrace = 0.0

                feat_records.append({
                    "match_id":           mid,
                    "scraped_at":         grp["scraped_at"].iloc[i],
                    "minutes_to_ko":      m2ko[i],
                    "bet_side":           side,
                    "current_odds":       current_odds,
                    "open_odds":          open_val,
                    "drop_from_open":     drop_from_open,
                    "drop_last_60":       drop_last_60,
                    "drop_last_30":       drop_last_30,
                    "volatility_last_60": volatility_last_60,
                    "change_count_last_60": int(change_count_last_60),
                    "retrace_after_drop": retrace,
                })

    feat_df = pd.DataFrame(feat_records)
    print(f"       Feature rows: {len(feat_df):,}  "
          f"(matches: {feat_df['match_id'].nunique():,})")

    # Dodaj margin info
    feat_df = feat_df.merge(
        oc[["open_margin", "close_margin"]].rename(
            columns={"open_margin": "margin_open", "close_margin": "margin_close"}
        ),
        left_on="match_id", right_index=True, how="left"
    )

    return feat_df


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 4 ·  ENTRY POLITIKE (SIMULACIJA ULAZA)
# ═══════════════════════════════════════════════════════════════════════════

def simulate_entries(feat_df: pd.DataFrame, oc: pd.DataFrame,
                     policy_params: dict) -> pd.DataFrame:
    """
    Generira entry tablicu. Za svaku politiku i svaki (match_id, bet_side):
    - Pronađi prvi snapshot koji zadovoljava uvjete
    - Zapiši entry_odds, entry_time, minutes_to_ko

    Politike:
      A) Late window (0-30 min do KO): drop_last_60 <= -X, retrace <= R
      B) Mid window (60-120 min do KO): drop_from_open <= -Y
      C) Any-drop: drop_from_open <= -Z (bilo kada)
    """
    print("[ENTRY] Simuliram entry politike …")

    entries = []

    for policy_name, params in policy_params.items():
        min_m2ko = params.get("min_m2ko", 0)
        max_m2ko = params.get("max_m2ko", 9999)
        drop_col = params.get("drop_col", "drop_from_open")
        drop_thresh = params.get("drop_thresh", -0.03)
        retrace_max = params.get("retrace_max", None)
        min_odds = params.get("min_odds", 1.10)
        max_odds = params.get("max_odds", 50.0)

        # Filter by time window
        windowed = feat_df[
            (feat_df["minutes_to_ko"] >= min_m2ko) &
            (feat_df["minutes_to_ko"] <= max_m2ko) &
            (feat_df["current_odds"] >= min_odds) &
            (feat_df["current_odds"] <= max_odds)
        ].copy()

        # Filter by drop threshold
        windowed = windowed[windowed[drop_col] <= drop_thresh]

        # Filter by retrace
        if retrace_max is not None:
            windowed = windowed[windowed["retrace_after_drop"] <= retrace_max]

        # Per (match_id, bet_side): uzmi PRVI qualifying snapshot
        windowed = windowed.sort_values(["match_id", "bet_side", "scraped_at"])
        first_entries = windowed.groupby(["match_id", "bet_side"]).first().reset_index()

        first_entries["policy"] = policy_name
        first_entries["entry_odds"] = first_entries["current_odds"]
        first_entries["entry_time"] = first_entries["scraped_at"]
        first_entries["entry_m2ko"] = first_entries["minutes_to_ko"]

        entries.append(first_entries)

    if not entries:
        print("       WARN: Nijedna politika nije generirala entry-je!")
        return pd.DataFrame()

    entry_df = pd.concat(entries, ignore_index=True)

    # Dodaj closing odds i outcome
    for side in ["1", "x", "2"]:
        entry_df = entry_df.merge(
            oc[[f"close_{side}"]].rename(columns={f"close_{side}": f"_close_{side}"}),
            left_on="match_id", right_index=True, how="left"
        )

    # Map closing po bet_side
    def get_closing(row):
        s = row["bet_side"]
        return row.get(f"_close_{s}", np.nan)
    entry_df["closing_odds"] = entry_df.apply(get_closing, axis=1)

    # Outcome per match
    entry_df = entry_df.merge(
        oc[["outcome", "match_date"]].rename(
            columns={"outcome": "_outcome", "match_date": "_match_date"}
        ),
        left_on="match_id", right_index=True, how="left"
    )
    entry_df["outcome"] = entry_df["_outcome"]
    entry_df["match_date"] = entry_df["_match_date"]

    # ── CLV ────────────────────────────────────────────────────────────
    entry_df["CLV_log"] = np.log(
        entry_df["entry_odds"].clip(lower=1.001) /
        entry_df["closing_odds"].clip(lower=1.001)
    )

    # ── Bet won? ──────────────────────────────────────────────────────
    entry_df["bet_won"] = entry_df["bet_side"] == entry_df["outcome"]
    entry_df["pnl"] = np.where(
        entry_df["bet_won"],
        entry_df["entry_odds"] - 1.0,
        -1.0
    )

    # Cleanup
    drop_cols = [c for c in entry_df.columns if c.startswith("_close_") or c.startswith("_")]
    entry_df.drop(columns=[c for c in drop_cols if c in entry_df.columns],
                  inplace=True, errors="ignore")

    # Time window bucket
    entry_df["time_window"] = pd.cut(
        entry_df["entry_m2ko"],
        bins=[0, 30, 60, 120, 999],
        labels=["0-30", "30-60", "60-120", "120+"],
        include_lowest=True
    )

    # Odds bucket
    entry_df["odds_bucket"] = pd.cut(
        entry_df["entry_odds"],
        bins=[1.0, 1.5, 2.0, 3.0, 5.0, 50.0],
        labels=["1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "5.0+"],
        include_lowest=True
    )

    for p in entry_df["policy"].unique():
        n = (entry_df["policy"] == p).sum()
        print(f"       Policy '{p}': {n:,} entries")

    return entry_df


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 5 ·  CLV CORE EVALUACIJA (GLAVNI KPI)
# ═══════════════════════════════════════════════════════════════════════════

def bootstrap_ci(data, stat_fn=np.median, n_iter=BOOTSTRAP_ITER, ci=0.95):
    """Bootstrap 95% CI za stat_fn."""
    if len(data) < 3:
        return stat_fn(data), np.nan, np.nan
    stats = []
    data_arr = np.array(data)
    for _ in range(n_iter):
        sample = np.random.choice(data_arr, size=len(data_arr), replace=True)
        stats.append(stat_fn(sample))
    stats = np.array(stats)
    lo = np.percentile(stats, (1 - ci) / 2 * 100)
    hi = np.percentile(stats, (1 + ci) / 2 * 100)
    return stat_fn(data_arr), lo, hi


def pct_positive(arr):
    return np.mean(arr > 0) * 100


def clv_evaluation(entry_df: pd.DataFrame) -> pd.DataFrame:
    """
    CLV evaluacija po politici i segmentima.
    Returns summary DataFrame.
    """
    print("\n[CLV]  ═══ CLV CORE EVALUACIJA ═══")

    if entry_df.empty:
        print("       SKIP: nema entry-ja")
        return pd.DataFrame()

    records = []

    for policy in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == policy]
        clv = pdf["CLV_log"].dropna().values

        # Overall
        med, lo, hi = bootstrap_ci(clv, np.median)
        pct = pct_positive(clv) if len(clv) > 0 else 0
        pct_val, pct_lo, pct_hi = bootstrap_ci(clv, pct_positive)

        flag = "" if len(clv) >= MIN_N_SEGMENT else " [LOW N]"
        records.append({
            "policy": policy, "segment": "ALL", "N": len(clv),
            "median_CLV": med, "CI_lo": lo, "CI_hi": hi,
            "pct_pos_clv": pct, "pct_pos_lo": pct_lo, "pct_pos_hi": pct_hi,
            "mean_CLV": np.mean(clv) if len(clv) > 0 else np.nan,
            "flag": flag
        })

        print(f"\n       Policy: {policy}{flag}")
        print(f"         N={len(clv):,}  median_CLV={med:+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"  %CLV>0={pct:.1f}%")

        # Segmentacija po time_window
        for tw in ["0-30", "30-60", "60-120", "120+"]:
            tw_clv = pdf[pdf["time_window"] == tw]["CLV_log"].dropna().values
            if len(tw_clv) < 3:
                continue
            med_tw, lo_tw, hi_tw = bootstrap_ci(tw_clv, np.median)
            pct_tw = pct_positive(tw_clv)
            flag_tw = "" if len(tw_clv) >= MIN_N_SEGMENT else " [LOW N]"
            records.append({
                "policy": policy, "segment": f"window_{tw}", "N": len(tw_clv),
                "median_CLV": med_tw, "CI_lo": lo_tw, "CI_hi": hi_tw,
                "pct_pos_clv": pct_tw, "pct_pos_lo": np.nan, "pct_pos_hi": np.nan,
                "mean_CLV": np.mean(tw_clv), "flag": flag_tw
            })
            print(f"         Window {tw:6s}: N={len(tw_clv):,}  "
                  f"med_CLV={med_tw:+.4f}  %pos={pct_tw:.1f}%{flag_tw}")

        # Segmentacija po odds_bucket
        for ob in ["1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "5.0+"]:
            ob_clv = pdf[pdf["odds_bucket"] == ob]["CLV_log"].dropna().values
            if len(ob_clv) < 3:
                continue
            med_ob, lo_ob, hi_ob = bootstrap_ci(ob_clv, np.median)
            pct_ob = pct_positive(ob_clv)
            flag_ob = "" if len(ob_clv) >= MIN_N_SEGMENT else " [LOW N]"
            records.append({
                "policy": policy, "segment": f"odds_{ob}", "N": len(ob_clv),
                "median_CLV": med_ob, "CI_lo": lo_ob, "CI_hi": hi_ob,
                "pct_pos_clv": pct_ob, "pct_pos_lo": np.nan, "pct_pos_hi": np.nan,
                "mean_CLV": np.mean(ob_clv), "flag": flag_ob
            })
            print(f"         Odds {ob:8s}: N={len(ob_clv):,}  "
                  f"med_CLV={med_ob:+.4f}  %pos={pct_ob:.1f}%{flag_ob}")

    summary = pd.DataFrame(records)
    return summary


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 6 ·  ROI/YIELD EVALUACIJA (SEKUNDARNO)
# ═══════════════════════════════════════════════════════════════════════════

def roi_evaluation(entry_df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """Flat-stake ROI + bootstrap CI. Dodaje na summary_df."""
    print("\n[ROI]  ═══ ROI/YIELD EVALUACIJA ═══")

    if entry_df.empty:
        print("       SKIP: nema entry-ja")
        return summary_df

    roi_records = []

    for policy in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == policy]
        pnl = pdf["pnl"].dropna().values

        if len(pnl) == 0:
            continue

        roi = np.mean(pnl) * 100  # percent
        roi_val, roi_lo, roi_hi = bootstrap_ci(pnl, np.mean)

        flag = "" if len(pnl) >= MIN_N_SEGMENT else " [LOW N]"
        print(f"       Policy '{policy}'{flag}: N={len(pnl):,}  "
              f"ROI={roi:+.2f}%  [{roi_lo*100:+.2f}%, {roi_hi*100:+.2f}%]  "
              f"Total PnL={np.sum(pnl):+.1f}u")

        roi_records.append({
            "policy": policy, "segment": "ALL",
            "ROI_pct": roi, "ROI_CI_lo": roi_lo * 100, "ROI_CI_hi": roi_hi * 100,
        })

    if roi_records:
        roi_df = pd.DataFrame(roi_records)
        summary_df = summary_df.merge(
            roi_df, on=["policy", "segment"], how="left"
        )

    return summary_df


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 7 ·  WALK-FORWARD / OUT-OF-SAMPLE
# ═══════════════════════════════════════════════════════════════════════════

def walk_forward(entry_df: pd.DataFrame, feat_df: pd.DataFrame,
                 oc: pd.DataFrame, policy_configs: dict) -> pd.DataFrame:
    """
    Walk-forward validacija:
    - Train = prvih 70% dana, Test = zadnjih 30%
    - Na trainu optimizuj pragove, na testu prijavi performanse
    """
    print("\n[WF]   ═══ WALK-FORWARD VALIDACIJA ═══")

    if entry_df.empty or "match_date" not in entry_df.columns:
        print("       SKIP: nema dovoljno podataka")
        return pd.DataFrame()

    dates = sorted(entry_df["match_date"].dropna().unique())
    if len(dates) < 2:
        print("       SKIP: samo 1 datum, walk-forward nemoguć")
        return pd.DataFrame()

    # Split
    split_idx = int(len(dates) * TRAIN_FRAC)
    split_idx = max(1, min(split_idx, len(dates) - 1))  # bar 1 dan u svakom
    train_dates = set(dates[:split_idx])
    test_dates  = set(dates[split_idx:])

    print(f"       Train dates: {len(train_dates)}  "
          f"({min(train_dates)} → {max(train_dates) if train_dates else '?'})")
    print(f"       Test dates:  {len(test_dates)}  "
          f"({min(test_dates) if test_dates else '?'} → {max(test_dates) if test_dates else '?'})")

    wf_records = []

    for policy in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == policy]
        train = pdf[pdf["match_date"].isin(train_dates)]
        test  = pdf[pdf["match_date"].isin(test_dates)]

        # Train stats
        train_clv = train["CLV_log"].dropna().values
        test_clv  = test["CLV_log"].dropna().values
        train_pnl = train["pnl"].dropna().values
        test_pnl  = test["pnl"].dropna().values

        train_med = np.median(train_clv) if len(train_clv) > 0 else np.nan
        test_med  = np.median(test_clv)  if len(test_clv)  > 0 else np.nan

        train_roi = np.mean(train_pnl) * 100 if len(train_pnl) > 0 else np.nan
        test_roi  = np.mean(test_pnl)  * 100 if len(test_pnl)  > 0 else np.nan

        # Bootstrap CI za test
        if len(test_clv) >= 3:
            _, tlo, thi = bootstrap_ci(test_clv, np.median)
        else:
            tlo, thi = np.nan, np.nan

        flag_train = "" if len(train_clv) >= MIN_N_SEGMENT else " [LOW N]"
        flag_test  = "" if len(test_clv)  >= MIN_N_SEGMENT else " [LOW N]"

        print(f"       Policy '{policy}':")
        print(f"         Train: N={len(train_clv):,}  med_CLV={train_med:+.4f}  "
              f"ROI={train_roi:+.2f}%{flag_train}")
        print(f"         Test:  N={len(test_clv):,}  med_CLV={test_med:+.4f}  "
              f"[{tlo:+.4f}, {thi:+.4f}]  ROI={test_roi:+.2f}%{flag_test}")

        wf_records.append({
            "policy": policy, "split": "train", "N": len(train_clv),
            "median_CLV": train_med, "ROI_pct": train_roi, "flag": flag_train
        })
        wf_records.append({
            "policy": policy, "split": "test", "N": len(test_clv),
            "median_CLV": test_med, "CI_lo": tlo, "CI_hi": thi,
            "ROI_pct": test_roi, "flag": flag_test
        })

    return pd.DataFrame(wf_records)


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 8 ·  MINIMALNI MODEL ZA PREDIKCIJU CLOSING-A
# ═══════════════════════════════════════════════════════════════════════════

def closing_prediction_model(feat_df: pd.DataFrame, oc: pd.DataFrame,
                              entry_df: pd.DataFrame) -> dict:
    """
    Predviđa hoće li se odds skratiti do closing-a.
    Target: y = ln(closing_odds / current_odds)  (negativno = shortening)
    Model: OLS linear regression (numpy only, no sklearn dependency).
    """
    print("\n[MODEL] ═══ CLOSING PREDICTION BASELINE ═══")

    # Pripremi dataset
    model_data = feat_df.copy()

    # Dodaj closing odds po bet_side
    for side in ["1", "x", "2"]:
        model_data = model_data.merge(
            oc[[f"close_{side}"]].rename(columns={f"close_{side}": f"_cls_{side}"}),
            left_on="match_id", right_index=True, how="left"
        )

    def get_close(row):
        s = row["bet_side"]
        col = f"_cls_{s}"
        return row.get(col, np.nan)

    model_data["closing_odds"] = model_data.apply(get_close, axis=1)

    # Target
    model_data["y"] = np.log(
        model_data["closing_odds"].clip(lower=1.001) /
        model_data["current_odds"].clip(lower=1.001)
    )

    # Drop NaN
    feature_cols = [
        "current_odds", "minutes_to_ko", "drop_last_60",
        "volatility_last_60", "change_count_last_60", "margin_open"
    ]
    # Replace NaN in margin
    model_data["margin_open"] = model_data["margin_open"].fillna(1.05)
    model_data["ln_current_odds"] = np.log(model_data["current_odds"].clip(lower=1.001))

    use_features = [
        "ln_current_odds", "minutes_to_ko", "drop_last_60",
        "volatility_last_60", "change_count_last_60", "margin_open"
    ]

    valid = model_data.dropna(subset=use_features + ["y"])
    if len(valid) < 20:
        print("       SKIP: premalo podataka za model")
        return {}

    # Sample for speed (OLS na 2M+ je nepotreban; 50k je dovoljno za stabilne koeficijente)
    if len(valid) > 50000:
        print(f"       Sampling 50,000 / {len(valid):,} rows for model fit …")
        valid = valid.sample(n=50000, random_state=RANDOM_SEED)

    X = valid[use_features].values
    y = valid["y"].values

    # Standardize
    X_mean = X.mean(axis=0)
    X_std  = X.std(axis=0)
    X_std[X_std < 1e-10] = 1.0
    X_norm = (X - X_mean) / X_std

    # Add intercept
    X_aug = np.column_stack([np.ones(len(X_norm)), X_norm])

    # OLS: beta = (X'X)^-1 X'y
    try:
        beta = np.linalg.lstsq(X_aug, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        print("       SKIP: OLS singularna matrica")
        return {}

    y_pred = X_aug @ beta

    # MAE
    mae = np.mean(np.abs(y - y_pred))
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))
    corr = np.corrcoef(y, y_pred)[0, 1] if np.std(y_pred) > 1e-10 else 0

    print(f"       N={len(valid):,}  MAE={mae:.5f}  RMSE={rmse:.5f}  Corr={corr:.3f}")

    # Klasifikacija: y < 0 (shortening)
    y_binary = (y < 0).astype(int)
    pred_binary = (y_pred < 0).astype(int)
    accuracy = np.mean(y_binary == pred_binary)

    # Pseudo-AUC via sampled Mann-Whitney (fast for large N)
    pos_preds = y_pred[y_binary == 1]
    neg_preds = y_pred[y_binary == 0]
    if len(pos_preds) > 0 and len(neg_preds) > 0:
        n_sample = min(5000, len(pos_preds))
        rng = np.random.default_rng(RANDOM_SEED)
        pos_sample = rng.choice(pos_preds, size=n_sample, replace=False) if len(pos_preds) > n_sample else pos_preds
        neg_sample = rng.choice(neg_preds, size=min(5000, len(neg_preds)), replace=False) if len(neg_preds) > 5000 else neg_preds
        auc = np.mean(pos_sample[:, None] < neg_sample[None, :])
    else:
        auc = 0.5

    print(f"       Classification (y<0 = shortening): Acc={accuracy:.3f}  AUC≈{auc:.3f}")
    print(f"       Shortening rate: {np.mean(y_binary)*100:.1f}%")

    # Feature importance (standardized coefficients)
    print(f"       Feature coefficients (standardized):")
    for i, feat in enumerate(use_features):
        print(f"         {feat:25s}: {beta[i+1]:+.5f}")

    # CLV uplift: bet only when model predicts shortening
    results = {
        "mae": mae, "rmse": rmse, "corr": corr, "accuracy": accuracy, "auc": auc,
        "N": len(valid), "beta": beta, "features": use_features,
        "X_mean": X_mean, "X_std": X_std
    }

    return results


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 9 ·  EXECUTION REALISM (SLIPPAGE)
# ═══════════════════════════════════════════════════════════════════════════

def slippage_analysis(entry_df: pd.DataFrame):
    """Pogoršaj entry_odds za 0.5% i 1.0% i ponovno izračunaj CLV."""
    print("\n[SLIP] ═══ EXECUTION REALISM ═══")

    if entry_df.empty:
        print("       SKIP: nema entry-ja")
        return

    print("       LIMITATION: Samo 1 izvor kvota → nema best-price/steam info.")
    print()

    for slip_pct in [0.5, 1.0, 2.0]:
        slip_factor = 1 - slip_pct / 100.0
        adj_odds = entry_df["entry_odds"] * slip_factor
        adj_clv = np.log(adj_odds.clip(lower=1.001) / entry_df["closing_odds"].clip(lower=1.001))

        for policy in entry_df["policy"].unique():
            mask = entry_df["policy"] == policy
            clv_arr = adj_clv[mask].dropna().values
            if len(clv_arr) < 3:
                continue
            med = np.median(clv_arr)
            pct = pct_positive(clv_arr)
            print(f"       Slippage -{slip_pct:.1f}%  Policy '{policy}': "
                  f"med_CLV={med:+.5f}  %pos={pct:.1f}%  N={len(clv_arr)}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
#  GRAFOVI  (svi zasebno, crna pozadina, zeleno/crveno)
# ═══════════════════════════════════════════════════════════════════════════

def plot_clv_distribution(entry_df, out_dir):
    """1) CLV distribucija po politici."""
    if entry_df.empty:
        return
    policies = entry_df["policy"].unique()
    fig, axes = plt.subplots(1, len(policies), figsize=(5 * len(policies), 5),
                              squeeze=False)
    for i, pol in enumerate(policies):
        ax = axes[0, i]
        clv = entry_df[entry_df["policy"] == pol]["CLV_log"].dropna().values
        if len(clv) == 0:
            continue

        colors = [CLR_POS if v > 0 else CLR_NEG for v in
                  np.histogram(clv, bins=40)[0]]
        n, bins, patches = ax.hist(clv, bins=40, edgecolor="#333333", alpha=0.85)
        for patch, val in zip(patches, n):
            bc = (patch.get_x() + patch.get_x() + patch.get_width()) / 2
            patch.set_facecolor(CLR_POS if bc > 0 else CLR_NEG)

        ax.axvline(0, color="white", ls="--", lw=0.8, alpha=0.6)
        ax.axvline(np.median(clv), color=CLR_NEUT, ls="-", lw=1.5,
                   label=f"Median={np.median(clv):+.4f}")
        ax.set_title(f"CLV Distribution – {pol}", fontsize=12, fontweight="bold")
        ax.set_xlabel("CLV_log")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = out_dir / "01_clv_distribution.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_clv_by_window(entry_df, out_dir):
    """2) CLV po time windowu sa CI."""
    if entry_df.empty:
        return
    policies = entry_df["policy"].unique()
    fig, ax = plt.subplots(figsize=(10, 6))

    x_labels = ["0-30", "30-60", "60-120", "120+"]
    width = 0.8 / max(len(policies), 1)

    for j, pol in enumerate(policies):
        pdf = entry_df[entry_df["policy"] == pol]
        meds, los, his, ns = [], [], [], []
        for tw in x_labels:
            clv = pdf[pdf["time_window"] == tw]["CLV_log"].dropna().values
            if len(clv) >= 3:
                m, lo, hi = bootstrap_ci(clv, np.median)
                meds.append(m)
                los.append(lo)
                his.append(hi)
                ns.append(len(clv))
            else:
                meds.append(np.nan)
                los.append(np.nan)
                his.append(np.nan)
                ns.append(0)

        x = np.arange(len(x_labels)) + j * width
        colors = [CLR_POS if m > 0 else CLR_NEG if m < 0 else CLR_NEUT
                  for m in meds]
        errs = [[max(m - lo, 0) for m, lo in zip(meds, los)],
                [max(hi - m, 0) for m, hi in zip(meds, his)]]

        ax.bar(x, meds, width, color=colors, alpha=0.8,
               yerr=errs, capsize=3, ecolor="white", label=pol)

        # N labels
        for xi, ni, mi in zip(x, ns, meds):
            if not np.isnan(mi):
                ax.text(xi, mi + 0.001 if mi >= 0 else mi - 0.003,
                        f"N={ni}", ha="center", fontsize=7, color="white")

    ax.axhline(0, color="white", ls="--", lw=0.8, alpha=0.5)
    ax.set_xticks(np.arange(len(x_labels)) + width * (len(policies) - 1) / 2)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Minutes to Kick-off Window")
    ax.set_ylabel("Median CLV_log")
    ax.set_title("CLV by Time Window (with 95% CI)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = out_dir / "02_clv_by_window.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_train_vs_test(wf_df, out_dir):
    """3) Train vs Test usporedba."""
    if wf_df is None or wf_df.empty:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    policies = wf_df["policy"].unique()
    x = np.arange(len(policies))
    w = 0.35

    train = wf_df[wf_df["split"] == "train"]
    test  = wf_df[wf_df["split"] == "test"]

    # CLV
    train_clv = [train[train["policy"] == p]["median_CLV"].values[0]
                 if len(train[train["policy"] == p]) > 0 else 0 for p in policies]
    test_clv  = [test[test["policy"] == p]["median_CLV"].values[0]
                 if len(test[test["policy"] == p]) > 0 else 0 for p in policies]

    colors_train = [CLR_POS if v > 0 else CLR_NEG for v in train_clv]
    colors_test  = [CLR_POS if v > 0 else CLR_NEG for v in test_clv]

    ax1.bar(x - w/2, train_clv, w, color=colors_train, alpha=0.7, label="Train", edgecolor="white", linewidth=0.5)
    ax1.bar(x + w/2, test_clv, w, color=colors_test, alpha=0.7, label="Test", edgecolor="white", linewidth=0.5)
    ax1.axhline(0, color="white", ls="--", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(policies, fontsize=9, rotation=15)
    ax1.set_ylabel("Median CLV")
    ax1.set_title("Train vs Test: CLV", fontweight="bold")
    ax1.legend()

    # ROI
    train_roi = [train[train["policy"] == p]["ROI_pct"].values[0]
                 if len(train[train["policy"] == p]) > 0 else 0 for p in policies]
    test_roi  = [test[test["policy"] == p]["ROI_pct"].values[0]
                 if len(test[test["policy"] == p]) > 0 else 0 for p in policies]

    colors_train_r = [CLR_POS if v > 0 else CLR_NEG for v in train_roi]
    colors_test_r  = [CLR_POS if v > 0 else CLR_NEG for v in test_roi]

    ax2.bar(x - w/2, train_roi, w, color=colors_train_r, alpha=0.7, label="Train", edgecolor="white", linewidth=0.5)
    ax2.bar(x + w/2, test_roi, w, color=colors_test_r, alpha=0.7, label="Test", edgecolor="white", linewidth=0.5)
    ax2.axhline(0, color="white", ls="--", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(policies, fontsize=9, rotation=15)
    ax2.set_ylabel("ROI %")
    ax2.set_title("Train vs Test: ROI", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    path = out_dir / "03_train_vs_test.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_clv_vs_roi(entry_df, out_dir):
    """4) CLV vs ROI scatter."""
    if entry_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for pol in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == pol]
        # Aggregate po match_id + bet_side
        agg = pdf.groupby(["match_id", "bet_side"]).agg(
            CLV=("CLV_log", "first"),
            PnL=("pnl", "first")
        ).dropna()
        if len(agg) == 0:
            continue
        ax.scatter(agg["CLV"], agg["PnL"], alpha=0.3, s=15, label=pol)

    ax.axhline(0, color="white", ls="--", lw=0.6, alpha=0.5)
    ax.axvline(0, color="white", ls="--", lw=0.6, alpha=0.5)
    ax.set_xlabel("CLV_log (Entry vs Closing)")
    ax.set_ylabel("PnL (units, flat stake)")
    ax.set_title("CLV vs ROI per Bet", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / "04_clv_vs_roi.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_clv_boxplot(entry_df, out_dir):
    """5) CLV boxplot po politici i segmentima."""
    if entry_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # By policy
    ax = axes[0]
    policies = sorted(entry_df["policy"].unique())
    data_box = [entry_df[entry_df["policy"] == p]["CLV_log"].dropna().values for p in policies]
    data_box = [d for d in data_box if len(d) > 0]
    policies_valid = [p for p, d in zip(policies,
                      [entry_df[entry_df["policy"] == p]["CLV_log"].dropna().values for p in policies])
                      if len(d) > 0]
    if data_box:
        bp = ax.boxplot(data_box, labels=policies_valid, patch_artist=True,
                        medianprops=dict(color=CLR_NEUT, linewidth=2),
                        whiskerprops=dict(color="white"),
                        capprops=dict(color="white"),
                        flierprops=dict(markeredgecolor="#666666", markersize=3))
        for patch, med_val in zip(bp["boxes"],
                                   [np.median(d) for d in data_box]):
            patch.set_facecolor(CLR_POS if med_val > 0 else CLR_NEG)
            patch.set_alpha(0.6)
    ax.axhline(0, color="white", ls="--", lw=0.8, alpha=0.5)
    ax.set_title("CLV by Policy", fontweight="bold")
    ax.set_ylabel("CLV_log")

    # By time window
    ax2 = axes[1]
    windows = ["0-30", "30-60", "60-120", "120+"]
    data_tw = [entry_df[entry_df["time_window"] == tw]["CLV_log"].dropna().values for tw in windows]
    data_tw_valid = [d for d in data_tw if len(d) > 0]
    windows_valid = [w for w, d in zip(windows, data_tw) if len(d) > 0]
    if data_tw_valid:
        bp2 = ax2.boxplot(data_tw_valid, labels=windows_valid, patch_artist=True,
                          medianprops=dict(color=CLR_NEUT, linewidth=2),
                          whiskerprops=dict(color="white"),
                          capprops=dict(color="white"),
                          flierprops=dict(markeredgecolor="#666666", markersize=3))
        for patch, med_val in zip(bp2["boxes"],
                                   [np.median(d) for d in data_tw_valid]):
            patch.set_facecolor(CLR_POS if med_val > 0 else CLR_NEG)
            patch.set_alpha(0.6)
    ax2.axhline(0, color="white", ls="--", lw=0.8, alpha=0.5)
    ax2.set_title("CLV by Time Window", fontweight="bold")
    ax2.set_ylabel("CLV_log")

    plt.tight_layout()
    path = out_dir / "05_clv_boxplot.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_odds_movement_heatmap(feat_df, out_dir):
    """6) Heatmap: prosječni drop po time window i odds bucket."""
    if feat_df.empty:
        return

    feat_df = feat_df.copy()
    feat_df["tw"] = pd.cut(
        feat_df["minutes_to_ko"], bins=[0, 30, 60, 120, 9999],
        labels=["0-30", "30-60", "60-120", "120+"], include_lowest=True
    )
    feat_df["ob"] = pd.cut(
        feat_df["current_odds"], bins=[1, 1.5, 2, 3, 5, 50],
        labels=["1.0-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", "5.0+"],
        include_lowest=True
    )

    pivot = feat_df.groupby(["tw", "ob"])["drop_from_open"].median().unstack()
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    data = pivot.values
    vmax = max(abs(np.nanmin(data)), abs(np.nanmax(data)), 0.01)

    # Custom colormap: red for negative (drop), green for positive (rise)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rg", [CLR_NEG, "#333333", CLR_POS])

    im = ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=10)
    ax.set_xlabel("Odds Bucket")
    ax.set_ylabel("Time Window (min to KO)")
    ax.set_title("Median Drop from Open (heatmap)", fontsize=13, fontweight="bold")

    # Annotate
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold")

    plt.colorbar(im, ax=ax, label="Median drop_from_open")
    plt.tight_layout()
    path = out_dir / "06_movement_heatmap.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_spider_chart(summary_df, entry_df, out_dir):
    """
    7) Spider/Radar chart: po politici, pozitivne metrike zeleno, negativne crveno.
    Crna pozadina.

    KPI: median_CLV, %CLV>0, ROI%, mean_CLV, N (normalized)
    """
    if summary_df.empty or entry_df.empty:
        return

    # Filtriraj samo 'ALL' segment
    all_summary = summary_df[summary_df["segment"] == "ALL"].copy()
    if all_summary.empty:
        return

    # Compute extra metrics
    metrics = ["median_CLV", "pct_pos_clv", "mean_CLV"]
    has_roi = "ROI_pct" in all_summary.columns
    if has_roi:
        metrics.append("ROI_pct")

    # Normaliziraj na 0-1 skalu za radar
    labels = []
    metric_names = []
    for m in metrics:
        vals = all_summary[m].dropna()
        if len(vals) == 0:
            continue
        metric_names.append(m)
        labels.append(m.replace("_", " ").title())

    if len(metric_names) < 3:
        return

    # Dodaj N (log skala za usporedivost)
    all_summary["N_score"] = np.log1p(all_summary["N"]) / max(np.log1p(all_summary["N"].max()), 1)
    metric_names.append("N_score")
    labels.append("Sample Size")

    # Add win rate
    for pol in all_summary["policy"].values:
        pdf = entry_df[entry_df["policy"] == pol]
        wr = pdf["bet_won"].mean() * 100 if len(pdf) > 0 else 0
        all_summary.loc[all_summary["policy"] == pol, "win_rate"] = wr
    metric_names.append("win_rate")
    labels.append("Win Rate %")

    N_metrics = len(metric_names)
    angles = np.linspace(0, 2 * np.pi, N_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_facecolor(BG_DARK)

    for _, row in all_summary.iterrows():
        pol_name = row["policy"]
        values = []
        raw_values = []
        for m in metric_names:
            v = row.get(m, 0)
            if pd.isna(v):
                v = 0
            raw_values.append(v)
            values.append(v)

        # Normalize each metric 0-1 range within all policies
        pass  # We do it globally below

    # Global normalization
    all_vals = {m: [] for m in metric_names}
    for _, row in all_summary.iterrows():
        for m in metric_names:
            v = row.get(m, 0)
            all_vals[m].append(v if not pd.isna(v) else 0)

    norm_ranges = {}
    for m in metric_names:
        vals = all_vals[m]
        mn, mx = min(vals), max(vals)
        if mn == mx:
            norm_ranges[m] = (mn - 1, mx + 1)
        else:
            rng = mx - mn
            norm_ranges[m] = (mn - rng * 0.1, mx + rng * 0.1)

    for _, row in all_summary.iterrows():
        pol_name = row["policy"]
        norm_values = []
        raw_values = []

        for m in metric_names:
            v = row.get(m, 0)
            if pd.isna(v):
                v = 0
            raw_values.append(v)
            lo, hi = norm_ranges[m]
            nv = (v - lo) / (hi - lo) if hi != lo else 0.5
            norm_values.append(max(0, min(1, nv)))

        norm_values += norm_values[:1]

        # Determine overall color: green if median CLV > 0
        med_clv = row.get("median_CLV", 0)
        color = CLR_POS if (med_clv and med_clv > 0) else CLR_NEG

        ax.plot(angles, norm_values, "o-", linewidth=2, label=pol_name,
                color=color, alpha=0.7)
        ax.fill(angles, norm_values, alpha=0.15, color=color)

        # Annotate raw values
        for a, nv, rv, m in zip(angles[:-1], norm_values[:-1], raw_values, metric_names):
            fmt = f"{rv:.4f}" if "CLV" in m or "mean" in m.lower() else f"{rv:.1f}"
            ax.annotate(fmt, xy=(a, nv), fontsize=7, color="white",
                        ha="center", va="bottom")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, color="white")
    ax.set_title("Policy Performance Radar", fontsize=14, fontweight="bold",
                 pad=20, color="white")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    # Style radar grid
    ax.spines["polar"].set_color("#444444")
    ax.grid(color="#444444", alpha=0.5)
    ax.tick_params(colors="white")

    plt.tight_layout()
    path = out_dir / "07_spider_radar.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_cumulative_pnl(entry_df, out_dir):
    """8) Kumulativni PnL po politici."""
    if entry_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    for pol in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == pol].sort_values("entry_time")
        cum = pdf["pnl"].cumsum()
        color = CLR_POS if cum.iloc[-1] > 0 else CLR_NEG
        ax.plot(range(len(cum)), cum.values, label=pol, lw=1.5, color=color, alpha=0.8)

    ax.axhline(0, color="white", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Bet # (chronological)")
    ax.set_ylabel("Cumulative PnL (units)")
    ax.set_title("Cumulative PnL by Policy", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / "08_cumulative_pnl.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_clv_over_time(entry_df, out_dir):
    """9) Rolling CLV over time."""
    if entry_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    for pol in entry_df["policy"].unique():
        pdf = entry_df[entry_df["policy"] == pol].sort_values("entry_time")
        if len(pdf) < 10:
            continue
        window = min(50, len(pdf) // 3)
        rolling = pdf["CLV_log"].rolling(window, min_periods=5).median()
        color = CLR_POS if rolling.iloc[-1] > 0 else CLR_NEG
        ax.plot(range(len(rolling)), rolling.values, label=f"{pol} (MA-{window})",
                lw=1.5, color=color, alpha=0.8)

    ax.axhline(0, color="white", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Bet # (chronological)")
    ax.set_ylabel("Rolling Median CLV_log")
    ax.set_title("Rolling CLV Over Time", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / "09_clv_rolling.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_snapshot_coverage(df, out_dir):
    """10) Histogram: broj prematch snapshotova po matchu."""
    prematch = df[(df["is_prematch"]) & (df["status"] == "upcoming")]
    counts = prematch.groupby("match_id").size()
    if len(counts) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(counts.values, bins=min(50, counts.max()), color="#64b5f6",
            edgecolor="#333333", alpha=0.8)
    ax.axvline(counts.median(), color=CLR_NEUT, ls="--", lw=1.5,
               label=f"Median={counts.median():.0f}")
    ax.set_xlabel("Number of prematch snapshots")
    ax.set_ylabel("Number of matches")
    ax.set_title("Prematch Snapshot Coverage", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / "10_snapshot_coverage.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_movement_distribution(feat_df, out_dir):
    """11) Distribution of drop_from_open across all snapshots."""
    if feat_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    drops = feat_df["drop_from_open"].dropna().values
    if len(drops) == 0:
        return

    n, bins, patches = ax.hist(drops, bins=60, edgecolor="#333333", alpha=0.85)
    for patch in patches:
        bc = (patch.get_x() + patch.get_x() + patch.get_width()) / 2
        patch.set_facecolor(CLR_NEG if bc < 0 else CLR_POS)

    ax.axvline(0, color="white", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(np.median(drops), color=CLR_NEUT, ls="-", lw=1.5,
               label=f"Median={np.median(drops):+.4f}")
    ax.set_xlabel("drop_from_open (negative = shortening)")
    ax.set_ylabel("Count")
    ax.set_title("Odds Movement Distribution (All Snapshots)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    path = out_dir / "11_movement_distribution.png"
    plt.savefig(path)
    plt.close()
    print(f"[PLOT] Saved {path.name}")


def plot_closing_vs_opening(oc, out_dir):
    """12) Opening vs Closing odds scatter (po svakom ishodu)."""
    if oc.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (side, label) in enumerate(zip(["1", "x", "2"], ["Home", "Draw", "Away"])):
        ax = axes[i]
        x = oc[f"open_{side}"].values
        y = oc[f"close_{side}"].values
        valid = ~(np.isnan(x) | np.isnan(y))
        x, y = x[valid], y[valid]

        if len(x) == 0:
            continue

        colors = [CLR_NEG if yi < xi else CLR_POS for xi, yi in zip(x, y)]
        ax.scatter(x, y, c=colors, alpha=0.3, s=8)
        mn, mx = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([mn, mx], [mn, mx], "w--", lw=0.8, alpha=0.5)
        ax.set_xlabel(f"Opening odds_{side}")
        ax.set_ylabel(f"Closing odds_{side}")
        ax.set_title(f"{label} ({side})", fontweight="bold")
        ax.set_xlim(0.9, min(mx * 1.1, 30))
        ax.set_ylim(0.9, min(mx * 1.1, 30))
        ax.grid(alpha=0.2)

    plt.suptitle("Opening vs Closing Odds", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = out_dir / "12_open_vs_close.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved {path.name}")


# ═══════════════════════════════════════════════════════════════════════════
#  MODUL 10 ·  EXECUTIVE SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

def executive_summary(summary_df, wf_df, entry_df, oc, model_results):
    """Kratki executive summary s brojkama i limitationima."""

    print("\n" + "═" * 72)
    print(" EXECUTIVE SUMMARY")
    print("═" * 72)

    n_matches = oc.shape[0] if oc is not None else 0
    n_bets = len(entry_df) if entry_df is not None and not entry_df.empty else 0
    date_range = ""
    if oc is not None and "match_date" in oc.columns:
        dmin = oc["match_date"].min()
        dmax = oc["match_date"].max()
        date_range = f"{dmin} → {dmax}"

    lines = [
        f"  Dataset: {n_matches} analyzable matches, {date_range}",
        f"  Total simulated bets: {n_bets}",
    ]

    if summary_df is not None and not summary_df.empty:
        all_rows = summary_df[summary_df["segment"] == "ALL"]
        for _, r in all_rows.iterrows():
            flag = r.get("flag", "")
            roi_str = ""
            if "ROI_pct" in r and not pd.isna(r["ROI_pct"]):
                roi_str = f"  ROI={r['ROI_pct']:+.2f}%"
            lines.append(
                f"  Policy '{r['policy']}': N={r['N']}  "
                f"median_CLV={r['median_CLV']:+.4f} "
                f"[{r['CI_lo']:+.4f},{r['CI_hi']:+.4f}]  "
                f"%CLV>0={r['pct_pos_clv']:.1f}%{roi_str}{flag}"
            )

    if model_results:
        lines.append(
            f"  Closing prediction model: MAE={model_results.get('mae', 0):.5f}  "
            f"Corr={model_results.get('corr', 0):.3f}  "
            f"AUC≈{model_results.get('auc', 0.5):.3f}"
        )

    lines += [
        "",
        "  LIMITATIONS:",
        "  • Samo 1 bookmaker → nema sharp reference niti best-price.",
        "  • match_date deriviran heuristikom (nema eksplicitnog polja).",
        "  • 5 dana podataka → walk-forward rezultati su INDIKATIVNI, ne definitivni.",
        "  • Timezone nepoznat → pretpostavka konzistentna s scraped_at.",
        "  • Odds movement može biti ograničen za manje lige.",
        "",
        "  TODO:",
        "  • Multi-book pipeline: dodati sharp/Pinnacle reference za pravi steam signal.",
        "  • Settlement automation: automatski dohvat rezultata.",
        "  • Best-odds routing: usporedba s više bookova u realnom vremenu.",
        "  • Dulji historijat: minimalno 2-4 tjedna za robustan walk-forward.",
    ]

    for l in lines:
        print(l)
    print("═" * 72 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 72)
    print(" DROPPING ODDS → CLV ANALYSIS")
    print(" " + "─" * 40)
    print(f" Data dir: {DATA_DIR}")
    print(f" Output:   {OUTPUT_DIR}")
    print("═" * 72 + "\n")

    # ── 0) Load & QC ─────────────────────────────────────────────────────
    df = load_data(DATA_DIR)
    df = normalize_types(df)
    df = infer_match_date_and_kickoff(df)
    df = dedupe_snapshots(df)
    data_coverage_report(df)
    df = no_lookahead_audit(df)

    # ── 1) Clean & Validate ──────────────────────────────────────────────
    df = clean_and_validate(df)

    # ── 2) Baseline: opening vs closing ──────────────────────────────────
    oc = build_opening_closing(df)
    baseline_evaluation(oc)

    # Check: koliko matcheva ima IKAKVI movement
    for side in ["1", "x", "2"]:
        moved = (oc[f"close_{side}"] != oc[f"open_{side}"]).sum()
        total = oc[f"close_{side}"].notna().sum()
        print(f"       odds_{side} moved: {moved}/{total} "
              f"({moved/max(total,1)*100:.1f}%)")
    print()

    # ── 3) Feature engineering ───────────────────────────────────────────
    feat_df = build_movement_features(df, oc)

    # ── 4) Entry policies ────────────────────────────────────────────────
    # Definicije politika (pragovi se biraju konzervativno za exploration)
    policy_configs = {
        "A_late30": {
            "min_m2ko": 0,
            "max_m2ko": 30,
            "drop_col": "drop_last_60",
            "drop_thresh": -0.02,     # 2% pad u zadnjih 60 min
            "retrace_max": 0.3,       # max 30% retrace
        },
        "B_mid120": {
            "min_m2ko": 30,
            "max_m2ko": 120,
            "drop_col": "drop_from_open",
            "drop_thresh": -0.03,     # 3% pad od otvaranja
            "retrace_max": None,
        },
        "C_anydrop": {
            "min_m2ko": 0,
            "max_m2ko": 9999,
            "drop_col": "drop_from_open",
            "drop_thresh": -0.05,     # 5% pad od otvaranja
            "retrace_max": 0.5,
        },
    }

    entry_df = simulate_entries(feat_df, oc, policy_configs)

    # ── 5) CLV Core Evaluation ───────────────────────────────────────────
    summary_df = clv_evaluation(entry_df)

    # ── 6) ROI/Yield Evaluation ──────────────────────────────────────────
    summary_df = roi_evaluation(entry_df, summary_df)

    # ── 7) Walk-Forward ──────────────────────────────────────────────────
    wf_df = walk_forward(entry_df, feat_df, oc, policy_configs)

    # ── 8) Closing prediction model ──────────────────────────────────────
    model_results = closing_prediction_model(feat_df, oc, entry_df)

    # ── 9) Execution realism ─────────────────────────────────────────────
    slippage_analysis(entry_df)

    # ── Grafovi ──────────────────────────────────────────────────────────
    print("\n[PLOT] Generiram grafove …\n")
    plot_clv_distribution(entry_df, OUTPUT_DIR)
    plot_clv_by_window(entry_df, OUTPUT_DIR)
    plot_train_vs_test(wf_df, OUTPUT_DIR)
    plot_clv_vs_roi(entry_df, OUTPUT_DIR)
    plot_clv_boxplot(entry_df, OUTPUT_DIR)
    plot_odds_movement_heatmap(feat_df, OUTPUT_DIR)
    plot_spider_chart(summary_df, entry_df, OUTPUT_DIR)
    plot_cumulative_pnl(entry_df, OUTPUT_DIR)
    plot_clv_over_time(entry_df, OUTPUT_DIR)
    plot_snapshot_coverage(df, OUTPUT_DIR)
    plot_movement_distribution(feat_df, OUTPUT_DIR)
    plot_closing_vs_opening(oc, OUTPUT_DIR)

    # ── Save performance table ───────────────────────────────────────────
    if summary_df is not None and not summary_df.empty:
        perf_path = OUTPUT_DIR / "policy_performance.csv"
        summary_df.to_csv(perf_path, index=False)
        print(f"\n[SAVE] policy_performance.csv → {perf_path}")
        print(f"\n       HEAD:")
        print(summary_df.head(10).to_string(index=False))

    if wf_df is not None and not wf_df.empty:
        wf_path = OUTPUT_DIR / "walk_forward_results.csv"
        wf_df.to_csv(wf_path, index=False)
        print(f"\n[SAVE] walk_forward_results.csv → {wf_path}")

    # ── 10) Executive summary ────────────────────────────────────────────
    executive_summary(summary_df, wf_df, entry_df, oc, model_results)


if __name__ == "__main__":
    main()
