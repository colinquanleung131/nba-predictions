#!/usr/bin/env python3
"""
NBA rebound predictions for every player in a matchup.

Usage (VS Code terminal):
    python -m pip install nba_api scikit-learn pandas numpy
    python nba_rebounds.py              # uses cached data when available
    python nba_rebounds.py --refresh    # re-download everything from stats.nba.com

What it does
  1. Downloads every player box score for the 2025-26 and 2026-27 seasons, plus player heights/positions.
  2. Builds team-game totals from those box scores, so team and opponent context is computed
     only from games BEFORE each game (no future information leaks into training).
  3. Engineers rebound-specific features: shot volume (FGA), shooting (FG%), misses (= rebound
     chances), rebounds the opponent ALLOWS, offensive/defensive rebound rates, pace,
     player rebound percentage, minutes, height, missing teammates, rest, and a
     "rebound chances x rebound rate x minutes" estimate.
  4. Compares several models on a time-based holdout and keeps the most accurate one.
  5. Prompts for a home and an away team and prints each player's predicted rebounds.
"""

import argparse
import os
import sys
import time
import unicodedata
import warnings

import numpy as np
import pandas as pd

try:
    from nba_api.stats.endpoints import LeagueGameLog, CommonTeamRoster, PlayerIndex
    from nba_api.stats.static import teams as static_teams
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, FunctionTransformer
    from sklearn.linear_model import RidgeCV, PoissonRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
except ModuleNotFoundError as e:
    sys.exit(f"Missing package: {e.name}\nInstall with:\n    {sys.executable} -m pip install "
             "nba_api scikit-learn pandas numpy")

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ---------------- CONFIG ----------------
SEASONS = ["2025-26", "2026-27"]   # oldest -> newest; the last one is the current season
SEASON_TYPE = "Regular Season"
MIN_PRIOR_GAMES = 3                # a player needs this many past games to be used / predicted
TEAM_WINDOW = 15                   # rolling window (games) for team / opponent context
REQUEST_SLEEP = 0.8                # pause between API calls (stats.nba.com rate-limits)
RANDOM_STATE = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nba_cache")
CURRENT_SEASON_CACHE_HOURS = 12    # re-download the current season if the cache is older than this
INACTIVE_DAYS = 14                 # flag players whose last game is older than this
# ----------------------------------------


# =====================================================================
# Download (with on-disk cache)
# =====================================================================
def fetch(endpoint_cls, retries=3, **kwargs):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            result = endpoint_cls(timeout=60, **kwargs)
            time.sleep(REQUEST_SLEEP)
            return result
        except Exception as e:
            last_err = e
            print(f"  {endpoint_cls.__name__} failed (attempt {attempt}/{retries}): {e}")
            time.sleep(3 * attempt)
    raise last_err


def cached(name, season, is_current, refresh, loader):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{name}_{season}.pkl")
    if os.path.exists(path) and not refresh:
        age_h = (time.time() - os.path.getmtime(path)) / 3600
        if not is_current or age_h < CURRENT_SEASON_CACHE_HOURS:
            return pd.read_pickle(path)
    df = loader()
    if len(df):
        df.to_pickle(path)
    return df


def get_player_logs(season):
    lg = fetch(LeagueGameLog, season=season, season_type_all_star=SEASON_TYPE,
               player_or_team_abbreviation="P").get_data_frames()[0]
    lg["SEASON"] = season
    return lg


def get_bio(season):
    df = fetch(PlayerIndex, season=season).get_data_frames()[0]
    return df.rename(columns={"PERSON_ID": "PLAYER_ID"})[["PLAYER_ID", "POSITION", "HEIGHT", "WEIGHT"]]


def to_minutes(x):
    if isinstance(x, str) and ":" in x:
        m, s = x.split(":")[:2]
        return float(m) + float(s) / 60
    return pd.to_numeric(x, errors="coerce")


def height_to_inches(h):
    try:
        ft, inch = str(h).split("-")
        return int(ft) * 12 + int(inch)
    except (ValueError, AttributeError):
        return np.nan


def clean_bio(bio):
    bio = bio.copy()
    bio["HEIGHT_IN"] = bio["HEIGHT"].apply(height_to_inches)
    bio["WEIGHT_LB"] = pd.to_numeric(bio["WEIGHT"], errors="coerce")
    pos = bio["POSITION"].fillna("").astype(str).str.upper()
    bio["IS_C"] = pos.str.contains("C").astype(int)
    bio["IS_F"] = pos.str.contains("F").astype(int)
    bio["IS_G"] = pos.str.contains("G").astype(int)
    return bio[["PLAYER_ID", "POSITION", "HEIGHT", "HEIGHT_IN", "WEIGHT_LB", "IS_C", "IS_F", "IS_G"]]


def load_data(refresh):
    logs, bios = [], []
    for i, s in enumerate(SEASONS):
        is_current = i == len(SEASONS) - 1
        print(f"Loading {s} ...")
        try:
            lg = cached("players", s, is_current, refresh, lambda: get_player_logs(s))
            if len(lg):
                logs.append(lg)
            else:
                print(f"  No games found for {s}.")
        except Exception as e:
            print(f"  Skipping {s} game logs: {e}")
        try:
            bios.append(cached("bio", s, is_current, refresh, lambda: get_bio(s)))
        except Exception as e:
            print(f"  Player heights/positions unavailable for {s}: {e}")
    if not logs:
        sys.exit("No data could be downloaded. Check your internet connection and try again.")

    pl = pd.concat(logs, ignore_index=True)
    pl["GAME_DATE"] = pd.to_datetime(pl["GAME_DATE"])
    pl["MIN"] = pl["MIN"].apply(to_minutes)
    pl = pl[pl["MIN"] > 0].copy()
    pl["HOME"] = pl["MATCHUP"].str.contains("vs.", regex=False).astype(int)

    gt = pl[["GAME_ID", "TEAM_ID"]].drop_duplicates()
    gt = gt.merge(gt, on="GAME_ID", suffixes=("", "_OTHER"))
    gt = gt[gt["TEAM_ID"] != gt["TEAM_ID_OTHER"]].rename(columns={"TEAM_ID_OTHER": "OPP_TEAM_ID"})
    pl = pl.merge(gt, on=["GAME_ID", "TEAM_ID"], how="inner")
    pl["ACTIVE"] = 1

    if bios:
        bio = clean_bio(pd.concat(bios, ignore_index=True).drop_duplicates("PLAYER_ID", keep="last"))
    else:
        bio = pd.DataFrame(columns=["PLAYER_ID", "POSITION", "HEIGHT", "HEIGHT_IN", "WEIGHT_LB",
                                    "IS_C", "IS_F", "IS_G"])
    return pl, bio


# =====================================================================
# Rolling helpers (vectorised, grouped)
# =====================================================================
def grp_prev(s, keys):
    """Value from the previous game in the group (so features never include the game itself)."""
    return s.groupby(keys, sort=False).shift(1)


def grp_roll(s, keys, window=None, how="mean", minp=1, span=None):
    g = s.groupby(keys, sort=False)
    if span is not None:
        r = g.ewm(span=span, min_periods=minp).mean()
    elif window is not None:
        r = getattr(g.rolling(window, min_periods=minp), how)()
    else:
        r = getattr(g.expanding(min_periods=minp), how)()
    r = r.reset_index(level=list(range(len(keys))), drop=True)
    return r.reindex(s.index)


def norm_name(s):
    """Lowercase, strip accents and punctuation: 'Nikola Jokić' -> 'nikola jokic'."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace(".", "").replace("'", "").replace("-", " ").split())


def safe_div(a, b):
    return a / b.where(b != 0)


# =====================================================================
# Team-game table and team / opponent context
# =====================================================================
SUM_COLS = ["MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "TOV", "PTS"]
TEAM_CTX = ["FGA", "FG_PCT", "MISSES", "FG3A_RATE", "FTA", "OREB", "DREB", "REB", "OREB_PCT", "DREB_PCT",
            "POSS", "FGA_ALLOWED", "FG_PCT_ALLOWED", "MISSES_FORCED", "FG3A_RATE_ALLOWED",
            "REB_ALLOWED", "OREB_ALLOWED", "DREB_ALLOWED"]


def make_team_games(pl):
    """One row per team per game, with that team's totals and its opponent's totals (O_*)."""
    keys = ["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "OPP_TEAM_ID", "HOME"]
    tg = pl.groupby(keys, as_index=False)[SUM_COLS].sum()
    opp = tg[["GAME_ID", "TEAM_ID"] + SUM_COLS].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", **{c: f"O_{c}" for c in SUM_COLS}})
    return tg.merge(opp, on=["GAME_ID", "OPP_TEAM_ID"], how="left")


def team_features(tg):
    """Adds per-game team stats, then pre-game rolling (last TEAM_WINDOW games) and season-to-date averages."""
    tg = tg.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    tg["FG_PCT"] = safe_div(tg["FGM"], tg["FGA"])
    tg["MISSES"] = tg["FGA"] - tg["FGM"]
    tg["FG3A_RATE"] = safe_div(tg["FG3A"], tg["FGA"])
    tg["OREB_PCT"] = safe_div(tg["OREB"], tg["OREB"] + tg["O_DREB"])
    tg["DREB_PCT"] = safe_div(tg["DREB"], tg["DREB"] + tg["O_OREB"])
    tg["POSS"] = 0.5 * ((tg["FGA"] - tg["OREB"] + tg["TOV"] + 0.44 * tg["FTA"])
                        + (tg["O_FGA"] - tg["O_OREB"] + tg["O_TOV"] + 0.44 * tg["O_FTA"]))
    tg["FGA_ALLOWED"] = tg["O_FGA"]
    tg["FG_PCT_ALLOWED"] = safe_div(tg["O_FGM"], tg["O_FGA"])
    tg["MISSES_FORCED"] = tg["O_FGA"] - tg["O_FGM"]
    tg["FG3A_RATE_ALLOWED"] = safe_div(tg["O_FG3A"], tg["O_FGA"])
    tg["REB_ALLOWED"] = tg["O_REB"]
    tg["OREB_ALLOWED"] = tg["O_OREB"]
    tg["DREB_ALLOWED"] = tg["O_DREB"]

    team, tszn = [tg["TEAM_ID"]], [tg["TEAM_ID"], tg["SEASON"]]
    feats = {}
    for c in TEAM_CTX:
        feats[f"{c}_L{TEAM_WINDOW}"] = grp_roll(grp_prev(tg[c], team), team, TEAM_WINDOW)
        feats[f"{c}_SZN"] = grp_roll(grp_prev(tg[c], tszn), tszn)
    return pd.concat([tg, pd.DataFrame(feats)], axis=1)


def team_ctx_cols():
    return [f"{c}_L{TEAM_WINDOW}" for c in TEAM_CTX] + [f"{c}_SZN" for c in TEAM_CTX]


# =====================================================================
# Teammate availability
# =====================================================================
def teammate_absence(rows):
    """
    For each team game: rebounds and minutes of 'regulars' (played in one of the team's previous 5 games)
    who are NOT playing. Also, for each player: how many of the team's previous 10 games they missed.
    """
    team_out, player_out = [], []
    for (season, team_id), g in rows.groupby(["SEASON", "TEAM_ID"], sort=False):
        order = (g[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
                 .sort_values(["GAME_DATE", "GAME_ID"])["GAME_ID"].tolist())
        active = g.pivot_table(index="GAME_ID", columns="PLAYER_ID", values="ACTIVE",
                               aggfunc="max").reindex(order).fillna(0).astype(bool)
        reb = g.pivot_table(index="GAME_ID", columns="PLAYER_ID", values="REB",
                            aggfunc="sum").reindex(index=order, columns=active.columns)
        mins = g.pivot_table(index="GAME_ID", columns="PLAYER_ID", values="MIN",
                             aggfunc="sum").reindex(index=order, columns=active.columns)

        reb_avg = reb.expanding().mean().shift(1).ffill()
        min_avg = mins.expanding().mean().shift(1).ffill()
        regular = active.astype(float).rolling(5, min_periods=1).max().shift(1).fillna(0).astype(bool)
        missing = regular & ~active

        team_out.append(pd.DataFrame({
            "GAME_ID": order, "TEAM_ID": team_id,
            "MISSING_REB": reb_avg.where(missing).sum(axis=1).values,
            "MISSING_MIN": min_avg.where(missing).sum(axis=1).values,
        }))

        seen_before = active.cummax().shift(1, fill_value=False)
        missed = (~active) & seen_before
        missed_l10 = missed.astype(float).rolling(10, min_periods=1).sum().shift(1).fillna(0)
        stacked = missed_l10.where(active).stack().rename("MISSED_L10").reset_index()
        stacked["TEAM_ID"] = team_id
        player_out.append(stacked)

    return pd.concat(team_out, ignore_index=True), pd.concat(player_out, ignore_index=True)


# =====================================================================
# Player features
# =====================================================================
def build_dataset(rows, team_games, bio):
    """
    rows: player-game rows (history + optional GAME_ID == 'PRED' rows with NaN stats).
    team_games: team-game rows from make_team_games (+ optional PRED rows).
    Every feature uses only games before the row's game.
    """
    tgf = team_features(team_games)
    ctx = team_ctx_cols()

    df = rows.drop(columns=[c for c in ["POSITION", "HEIGHT", "HEIGHT_IN", "WEIGHT_LB",
                                        "IS_C", "IS_F", "IS_G"] if c in rows.columns])
    # this game's team / opponent totals (used only for shifted rebound-rate features)
    game_tot = tgf[["GAME_ID", "TEAM_ID", "MIN", "OREB", "DREB", "REB", "O_OREB", "O_DREB", "O_REB"]].rename(
        columns={"MIN": "T_MIN", "OREB": "T_OREB", "DREB": "T_DREB", "REB": "T_REB"})
    df = df.merge(game_tot, on=["GAME_ID", "TEAM_ID"], how="left")
    # pre-game team context (TM_) and opponent context (OPP_)
    df = df.merge(tgf[["GAME_ID", "TEAM_ID"] + ctx].rename(columns={c: f"TM_{c}" for c in ctx}),
                  on=["GAME_ID", "TEAM_ID"], how="left")
    df = df.merge(tgf[["GAME_ID", "TEAM_ID"] + ctx].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", **{c: f"OPP_{c}" for c in ctx}}),
        on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    P, PS = [df["PLAYER_ID"]], [df["PLAYER_ID"], df["SEASON"]]
    f = {}

    # per-game derived stats
    df["MISSES"] = df["FGA"] - df["FGM"]
    floor_share = safe_div(df["MIN"], df["T_MIN"] / 5)          # fraction of the game on the floor
    df["OREB_CH"] = floor_share * (df["T_OREB"] + df["O_DREB"])  # available offensive boards while on floor
    df["DREB_CH"] = floor_share * (df["T_DREB"] + df["O_OREB"])
    df["REB_CH"] = floor_share * (df["T_REB"] + df["O_REB"])

    # --- recent form ---
    for c, wins in {"REB": (3, 5, 10, 20), "OREB": (5, 10), "DREB": (5, 10), "MIN": (3, 5, 10),
                    "FGA": (5, 10), "MISSES": (10,), "FG3A": (10,), "FTA": (10,), "PTS": (10,)}.items():
        prev = grp_prev(df[c], P)
        for w in wins:
            f[f"{c}_L{w}"] = grp_roll(prev, P, w)
        if c in ("REB", "MIN", "OREB", "DREB"):
            f[f"{c}_EWM"] = grp_roll(prev, P, span=8)
    prev_reb = grp_prev(df["REB"], P)
    f["REB_MED10"] = grp_roll(prev_reb, P, 10, "median")
    f["REB_SD10"] = grp_roll(prev_reb, P, 10, "std", minp=2)
    f["REB_MAX10"] = grp_roll(prev_reb, P, 10, "max")
    f["MIN_SD10"] = grp_roll(grp_prev(df["MIN"], P), P, 10, "std", minp=2)

    # --- shooting (sum-based, so a 1-for-1 night doesn't count as 100%) ---
    pfgm, pfga = grp_prev(df["FGM"], P), grp_prev(df["FGA"], P)
    f["FG_PCT_L10"] = safe_div(grp_roll(pfgm, P, 10, "sum"), grp_roll(pfga, P, 10, "sum"))
    f["FG3A_RATE_L10"] = safe_div(grp_roll(grp_prev(df["FG3A"], P), P, 10, "sum"),
                                  grp_roll(pfga, P, 10, "sum"))
    sfgm, sfga = grp_prev(df["FGM"], PS), grp_prev(df["FGA"], PS)
    f["FG_PCT_SZN"] = safe_div(grp_roll(sfgm, PS, how="sum"), grp_roll(sfga, PS, how="sum"))
    f["FGA_SZN"] = grp_roll(sfga, PS)

    # --- season averages and per-36 rates ---
    smin = grp_prev(df["MIN"], PS)
    f["MIN_SZN"] = grp_roll(smin, PS)
    sum_min_szn = grp_roll(smin, PS, how="sum")
    sum_min_l10 = grp_roll(grp_prev(df["MIN"], P), P, 10, "sum")
    for c in ["REB", "OREB", "DREB"]:
        s = grp_prev(df[c], PS)
        f[f"{c}_SZN"] = grp_roll(s, PS)
        f[f"{c}_PER36_SZN"] = 36 * safe_div(grp_roll(s, PS, how="sum"), sum_min_szn)
        f[f"{c}_PER36_L10"] = 36 * safe_div(grp_roll(grp_prev(df[c], P), P, 10, "sum"), sum_min_l10)

    # --- rebound percentage: share of available rebounds grabbed while on the floor ---
    for c in ["REB", "OREB", "DREB"]:
        num, den = grp_prev(df[c], P), grp_prev(df[f"{c}_CH"], P)
        f[f"{c}_PCT_L20"] = safe_div(grp_roll(num, P, 20, "sum"), grp_roll(den, P, 20, "sum"))
        num_s, den_s = grp_prev(df[c], PS), grp_prev(df[f"{c}_CH"], PS)
        f[f"{c}_PCT_SZN"] = safe_div(grp_roll(num_s, PS, how="sum"), grp_roll(den_s, PS, how="sum"))
    share = safe_div(df["REB"], df["T_REB"])
    f["TEAM_REB_SHARE_L10"] = grp_roll(grp_prev(share, P), P, 10)

    # --- game context ---
    rest = df.groupby("PLAYER_ID", sort=False)["GAME_DATE"].diff().dt.days
    f["REST_DAYS"] = rest.clip(0, 10).fillna(10)
    f["B2B"] = (rest == 1).astype(int)
    f["LONG_LAYOFF"] = (rest > 10).astype(int)
    f["GP_PRIOR"] = df.groupby("PLAYER_ID", sort=False).cumcount()
    f["GP_SZN"] = df.groupby(["PLAYER_ID", "SEASON"], sort=False).cumcount()
    df = pd.concat([df, pd.DataFrame(f, index=df.index)], axis=1)

    # --- teammates out ---
    team_abs, player_abs = teammate_absence(df)
    df = df.merge(team_abs, on=["GAME_ID", "TEAM_ID"], how="left")
    df = df.merge(player_abs, on=["GAME_ID", "TEAM_ID", "PLAYER_ID"], how="left")

    # --- height / weight / position ---
    df = df.merge(bio, on="PLAYER_ID", how="left")

    # --- matchup interactions ---
    W = TEAM_WINDOW
    df["EXP_POSS"] = (df[f"TM_POSS_L{W}"] + df[f"OPP_POSS_L{W}"]) / 2
    # my team's shots that will miss  (my FGA x (1 - FG%)), blended with how many misses the opponent forces
    df["EXP_OREB_CHANCES"] = (df[f"TM_MISSES_L{W}"] + df[f"OPP_MISSES_FORCED_L{W}"]) / 2
    # opponent's misses, blended with how many misses my team forces
    df["EXP_DREB_CHANCES"] = (df[f"OPP_MISSES_L{W}"] + df[f"TM_MISSES_FORCED_L{W}"]) / 2
    # rebounds available on each end, from both teams' tendencies (includes the opponent's REB allowed)
    df["EXP_OREB_AVAIL"] = ((df[f"TM_OREB_L{W}"] + df[f"TM_DREB_ALLOWED_L{W}"])
                            + (df[f"OPP_OREB_ALLOWED_L{W}"] + df[f"OPP_DREB_L{W}"])) / 2
    df["EXP_DREB_AVAIL"] = ((df[f"TM_DREB_L{W}"] + df[f"TM_OREB_ALLOWED_L{W}"])
                            + (df[f"OPP_OREB_L{W}"] + df[f"OPP_DREB_ALLOWED_L{W}"])) / 2
    df["OPP_REB_ALLOWED_VS_AVG"] = df[f"OPP_REB_ALLOWED_L{W}"] - df[f"TM_REB_ALLOWED_L{W}"]
    df["TM_OREB_PCT_X_OPP_DREB_PCT"] = df[f"TM_OREB_PCT_L{W}"] * (1 - df[f"OPP_DREB_PCT_L{W}"])

    # "physics" estimate: rebound rate x rebounds available x share of the game played
    oreb_pct = df["OREB_PCT_L20"].fillna(df["OREB_PCT_SZN"])
    dreb_pct = df["DREB_PCT_L20"].fillna(df["DREB_PCT_SZN"])
    df["FORMULA_REB"] = (oreb_pct * df["EXP_OREB_AVAIL"] + dreb_pct * df["EXP_DREB_AVAIL"]) * df["MIN_EWM"] / 48
    df["FORMULA_REB_SZN"] = ((df["OREB_PCT_SZN"].fillna(oreb_pct) * df["EXP_OREB_AVAIL"]
                              + df["DREB_PCT_SZN"].fillna(dreb_pct) * df["EXP_DREB_AVAIL"])
                             * df["MIN_SZN"].fillna(df["MIN_EWM"]) / 48)
    # share of the missing teammates' minutes / boards this player could absorb
    df["MISSING_REB_X_SHARE"] = df["MISSING_REB"] * df["TEAM_REB_SHARE_L10"]
    df["MISSING_MIN_X_MIN"] = df["MISSING_MIN"] * df["MIN_EWM"] / 240
    return df


def feature_list(df):
    W = TEAM_WINDOW
    player = [
        "REB_L3", "REB_L5", "REB_L10", "REB_L20", "REB_EWM", "REB_MED10", "REB_SD10", "REB_MAX10", "REB_SZN",
        "OREB_L5", "OREB_L10", "OREB_EWM", "OREB_SZN", "DREB_L5", "DREB_L10", "DREB_EWM", "DREB_SZN",
        "MIN_L3", "MIN_L5", "MIN_L10", "MIN_EWM", "MIN_SZN", "MIN_SD10",
        "FGA_L5", "FGA_L10", "FGA_SZN", "FG_PCT_L10", "FG_PCT_SZN", "MISSES_L10",
        "FG3A_L10", "FG3A_RATE_L10", "FTA_L10", "PTS_L10",
        "REB_PER36_SZN", "OREB_PER36_SZN", "DREB_PER36_SZN",
        "REB_PER36_L10", "OREB_PER36_L10", "DREB_PER36_L10",
        "REB_PCT_L20", "OREB_PCT_L20", "DREB_PCT_L20", "REB_PCT_SZN", "OREB_PCT_SZN", "DREB_PCT_SZN",
        "TEAM_REB_SHARE_L10",
        "HEIGHT_IN", "WEIGHT_LB", "IS_C", "IS_F", "IS_G",
    ]
    game = ["HOME", "REST_DAYS", "B2B", "LONG_LAYOFF", "GP_PRIOR", "GP_SZN", "MISSED_L10",
            "MISSING_REB", "MISSING_MIN", "MISSING_REB_X_SHARE", "MISSING_MIN_X_MIN"]
    ctx = [f"{side}_{c}" for side in ("TM", "OPP") for c in team_ctx_cols()]
    inter = ["EXP_POSS", "EXP_OREB_CHANCES", "EXP_DREB_CHANCES", "EXP_OREB_AVAIL", "EXP_DREB_AVAIL",
             "OPP_REB_ALLOWED_VS_AVG", "TM_OREB_PCT_X_OPP_DREB_PCT", "FORMULA_REB", "FORMULA_REB_SZN"]
    return [c for c in player + game + ctx + inter if c in df.columns]


# =====================================================================
# Models
# =====================================================================
def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def hgb(**kw):
    params = dict(loss="poisson", learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
                  min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=40, random_state=RANDOM_STATE)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


class SplitReboundModel:
    """Separate gradient-boosting models for offensive and defensive rebounds; REB = OREB + DREB."""
    uses_frame = True

    def __init__(self):
        self.o, self.d = hgb(), hgb()

    def fit(self, X, frame):
        self.o.fit(X, frame["OREB"])
        self.d.fit(X, frame["DREB"])
        return self

    def predict(self, X):
        return self.o.predict(X) + self.d.predict(X)


class BlendModel:
    """Average of several models' predictions."""
    uses_frame = True

    def __init__(self, names):
        self.names = names
        self.members = [make_candidates()[n] for n in names]

    def fit(self, X, frame):
        for m in self.members:
            fit_model(m, X, frame)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def make_candidates():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 12))),
        "PoissonGLM": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(_log1p_nonneg),
                                    StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=3000)),
        "HistGB-Poisson": hgb(),
        "HistGB-Poisson (deep, slow LR)": hgb(learning_rate=0.03, max_iter=1500, max_leaf_nodes=63,
                                              min_samples_leaf=80, l2_regularization=3.0),
        "HistGB-SquaredError": hgb(loss="squared_error"),
        "HistGB OREB+DREB split": SplitReboundModel(),
    }


def fit_model(model, X, frame):
    if getattr(model, "uses_frame", False):
        return model.fit(X, frame)
    return model.fit(X, frame["REB"])


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p), "Within 2 REB": np.mean(np.abs(y - p) <= 2)}


def permutation_importance_mae(model, X, y, features, top=15, sample=6000):
    """MAE increase when each feature is shuffled (bigger = more important)."""
    rng = np.random.default_rng(RANDOM_STATE)
    if len(X) > sample:
        idx = rng.choice(len(X), sample, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    X = X.copy()
    base = mean_absolute_error(y, model.predict(X))
    out = []
    for c in features:
        orig = X[c].values.copy()
        X[c] = rng.permutation(orig)
        out.append((c, mean_absolute_error(y, model.predict(X)) - base))
        X[c] = orig
    return pd.DataFrame(out, columns=["Feature", "MAE increase"]).sort_values(
        "MAE increase", ascending=False).head(top)


def train(train_df, features, show_importance=True):
    cutoff = train_df["GAME_DATE"].quantile(0.80)
    tr = train_df[train_df["GAME_DATE"] <= cutoff]
    te = train_df[train_df["GAME_DATE"] > cutoff]
    print(f"\nModel selection: train {len(tr):,} rows (through {cutoff.date()}), "
          f"test {len(te):,} later rows")

    rows, preds = [], {}
    for name, col in [("Baseline: last-10 avg", "REB_L10"), ("Baseline: season avg", "REB_SZN")]:
        p = te[col].fillna(te["REB_L10"]).fillna(tr["REB"].mean())
        rows.append({"Model": name, **metrics(te["REB"], p)})

    for name, mdl in make_candidates().items():
        print(f"  fitting {name} ...".ljust(60), end="\r")
        fit_model(mdl, tr[features], tr)
        preds[name] = np.clip(mdl.predict(te[features]), 0, None)
        rows.append({"Model": name, **metrics(te["REB"], preds[name])})

    # blend of the two best single models
    ranked = sorted(preds, key=lambda n: mean_absolute_error(te["REB"], preds[n]))
    blend_names = ranked[:2]
    blend_label = f"Blend: {blend_names[0]} + {blend_names[1]}"
    preds[blend_label] = np.mean([preds[n] for n in blend_names], axis=0)
    rows.append({"Model": blend_label, **metrics(te["REB"], preds[blend_label])})

    res = pd.DataFrame(rows)
    model_rows = res[~res["Model"].str.startswith("Baseline")]
    best = model_rows.loc[model_rows["MAE"].idxmin(), "Model"]
    res["Chosen"] = np.where(res["Model"] == best, "<--", "")
    print(" " * 60)
    print(res.round(3).to_string(index=False))

    if show_importance:
        tmp = BlendModel(blend_names) if best == blend_label else make_candidates()[best]
        fit_model(tmp, tr[features], tr)
        print("\nTop features (how much test MAE gets worse when the feature is scrambled):")
        print(permutation_importance_mae(tmp, te[features], te["REB"], features).round(4).to_string(index=False))

    final = BlendModel(blend_names) if best == blend_label else make_candidates()[best]
    fit_model(final, train_df[features], train_df)
    print(f"\nFinal model: {best} (refit on all {len(train_df):,} rows)")
    return final, best


# =====================================================================
# Prediction
# =====================================================================
class Predictor:
    def __init__(self, pl, bio, team_games, features, model):
        self.pl, self.bio, self.team_games = pl, bio, team_games
        self.features, self.model = features, model
        self.current_season = pl.sort_values("GAME_DATE")["SEASON"].iloc[-1]
        played = set(pl["TEAM_ID"].unique())
        st = [t for t in static_teams.get_teams() if t["id"] in played]
        self.team_ids = {t["full_name"]: t["id"] for t in st}
        self.team_abbr = {t["full_name"]: t["abbreviation"] for t in st}
        self.aliases = {t["full_name"]: {t["full_name"].lower(), t["abbreviation"].lower(),
                                         t["nickname"].lower(), t["city"].lower()} for t in st}
        self._roster_cache = {}

    def resolve_team(self, text):
        q = text.strip().lower()
        if not q:
            return None, []
        exact = [n for n, a in self.aliases.items() if q in a]
        if len(exact) == 1:
            return exact[0], []
        hits = exact or [n for n in self.team_ids if q in n.lower()]
        if len(hits) == 1:
            return hits[0], []
        return None, hits

    def get_roster(self, team_id):
        if team_id in self._roster_cache:
            return self._roster_cache[team_id]
        roster = None
        try:
            r = fetch(CommonTeamRoster, team_id=team_id, season=self.current_season).get_data_frames()[0]
            if len(r):
                roster = r.rename(columns={"PLAYER": "PLAYER_NAME"})
                for c in ["POSITION", "HEIGHT", "WEIGHT"]:
                    if c not in roster.columns:
                        roster[c] = np.nan
                roster = roster[["PLAYER_ID", "PLAYER_NAME", "POSITION", "HEIGHT", "WEIGHT"]]
        except Exception as e:
            print("  Roster endpoint failed, using players who last played for this team:", e)
        if roster is None:
            last = self.pl.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(1)
            last = last[(last["TEAM_ID"] == team_id) & (last["SEASON"] == self.current_season)]
            roster = last[["PLAYER_ID", "PLAYER_NAME"]].merge(
                self.bio[["PLAYER_ID", "POSITION", "HEIGHT"]], on="PLAYER_ID", how="left")
            roster["WEIGHT"] = np.nan
        self._roster_cache[team_id] = roster
        return roster

    def predict(self, home, away, game_date, exclude_terms=()):
        ids = {home: self.team_ids[home], away: self.team_ids[away]}
        sides = [(home, ids[home], ids[away], 1), (away, ids[away], ids[home], 0)]

        rosters, pred_rows, excluded = {}, [], []
        terms = [norm_name(t) for t in exclude_terms if norm_name(t)]
        for team, tid, oid, is_home in sides:
            roster = self.get_roster(tid)
            rosters[team] = roster
            for _, p in roster.iterrows():
                if any(t in norm_name(p["PLAYER_NAME"]) for t in terms):
                    excluded.append((team, p["PLAYER_NAME"]))
                    continue
                pred_rows.append({"PLAYER_ID": p["PLAYER_ID"], "PLAYER_NAME": p["PLAYER_NAME"],
                                  "TEAM_ID": tid, "OPP_TEAM_ID": oid, "HOME": is_home,
                                  "SEASON": self.current_season, "GAME_DATE": game_date,
                                  "GAME_ID": "PRED", "ACTIVE": 1})
        unmatched = [t for t in terms if not any(t in norm_name(n) for _, n in excluded)]
        future = pd.DataFrame(pred_rows)

        # bio: prefer roster height/weight/position for tonight's players
        roster_all = pd.concat(rosters.values(), ignore_index=True)
        rb = clean_bio(roster_all[["PLAYER_ID", "POSITION", "HEIGHT", "WEIGHT"]])
        bio = pd.concat([self.bio[~self.bio["PLAYER_ID"].isin(rb["PLAYER_ID"])],
                         rb.combine_first(self.bio.set_index("PLAYER_ID").reindex(rb["PLAYER_ID"])
                                          .reset_index()[rb.columns])], ignore_index=True)

        # history of every rostered player (excluded ones too, so their absence is counted)
        hist = self.pl[self.pl["PLAYER_ID"].isin(roster_all["PLAYER_ID"]) & (self.pl["GAME_DATE"] < game_date)]
        tg_hist = self.team_games[self.team_games["GAME_DATE"] < game_date]
        tg_pred = pd.DataFrame([{"SEASON": self.current_season, "GAME_ID": "PRED", "GAME_DATE": game_date,
                                 "TEAM_ID": tid, "OPP_TEAM_ID": oid, "HOME": h} for _, tid, oid, h in sides])
        data = build_dataset(pd.concat([hist, future], ignore_index=True),
                             pd.concat([tg_hist, tg_pred], ignore_index=True), bio)
        data = data[data["GAME_ID"] == "PRED"].copy()

        last_game = hist.groupby("PLAYER_ID")["GAME_DATE"].max()
        data["LAST_GAME"] = data["PLAYER_ID"].map(last_game)
        ok = data["GP_PRIOR"] >= MIN_PRIOR_GAMES
        data["REB_PRED"] = np.nan
        if ok.any():
            data.loc[ok, "REB_PRED"] = np.clip(self.model.predict(data.loc[ok, self.features]), 0, None)
        name_by_id = {v: k for k, v in ids.items()}
        data["TEAM_NAME"] = data["TEAM_ID"].map(name_by_id)
        return data, excluded, unmatched


def fmt_pct(x):
    return "-" if pd.isna(x) else f"{100 * x:.1f}%"


def print_team(data, team, label, game_date, excluded):
    W = TEAM_WINDOW
    t = data[data["TEAM_NAME"] == team].sort_values(["REB_PRED", "MIN_L10"], ascending=False,
                                                     na_position="last")
    r = t.iloc[0]
    stale = (game_date - t["LAST_GAME"]).dt.days > INACTIVE_DAYS
    note = np.where(t["LAST_GAME"].isna(), "no games", np.where(stale, "inactive?", ""))
    table = pd.DataFrame({
        "Player": t["PLAYER_NAME"].values,
        "Pos": t["POSITION"].fillna("").values,
        "Ht": t["HEIGHT"].fillna("").values,
        "GP": t["GP_PRIOR"].astype(int).values,
        "Last game": t["LAST_GAME"].dt.strftime("%Y-%m-%d").fillna("-").values,
        "MIN L10": t["MIN_L10"].round(1).values,
        "REB PRED": t["REB_PRED"].round(1).values,
        "| L5": t["REB_L5"].round(1).values,
        "L10": t["REB_L10"].round(1).values,
        "Season": t["REB_SZN"].round(1).values,
        "REB%": [fmt_pct(x) for x in t["REB_PCT_L20"]],
        "Note": note,
    })
    total = t["REB_PRED"].sum()
    out = [n for tm, n in excluded if tm == team]
    print("\n" + "=" * 110)
    print(f" {label}: {team}    Predicted team rebounds (listed players): {total:.1f}")
    print(f" Last {W} games: FGA {r[f'TM_FGA_L{W}']:.1f} | FG% {fmt_pct(r[f'TM_FG_PCT_L{W}'])} | "
          f"REB {r[f'TM_REB_L{W}']:.1f} | REB allowed {r[f'TM_REB_ALLOWED_L{W}']:.1f} | "
          f"OREB% {fmt_pct(r[f'TM_OREB_PCT_L{W}'])} | DREB% {fmt_pct(r[f'TM_DREB_PCT_L{W}'])}")
    print(f" Tonight: expected own misses {r['EXP_OREB_CHANCES']:.1f}, opponent misses "
          f"{r['EXP_DREB_CHANCES']:.1f}, possessions {r['EXP_POSS']:.1f}")
    if out:
        print(f" Out (excluded): {', '.join(out)}  -> regulars' missing rebounds: {r['MISSING_REB']:.1f}/game")
    print("=" * 110)
    print(table.to_string(index=False, na_rep="-"))


def print_legend():
    print(f"""
{'-' * 110}
 COLUMN GUIDE
{'-' * 110}
 Player      Player on the team's current roster.
 Pos / Ht    Listed position (G guard, F forward, C center) and height.
 GP          Games of history the model has for the player (both seasons, any team).
 Last game   Player's most recent game. Note says "inactive?" if it is more than {INACTIVE_DAYS} days old:
             the player may be injured. Rerun and exclude them so teammates get their rebounds.
 MIN L10     Average minutes over the last 10 games.
 REB PRED    PREDICTED REBOUNDS for this game. Rows are sorted by this.
 | L5 / L10  Actual rebounds per game over the last 5 / 10 games, for comparison.
 Season      Actual rebounds per game this season.
 REB%        Share of available rebounds the player grabs while on the floor (last 20 games).

 Team header lines
 FGA / FG%   Team shot attempts and accuracy, last {TEAM_WINDOW} games. More attempts at a lower % = more misses
             = more offensive rebound chances.
 REB allowed Rebounds the team gives up to opponents per game. A high number on the OPPONENT boosts
             your players' predictions.
 OREB%/DREB% Share of available offensive / defensive rebounds the team collects.
 Expected own misses / opponent misses   Projected rebound chances on each end tonight.
 Missing rebounds   Rebounds per game of excluded regulars; the model redistributes them.

 Notes
 - Predictions are expected averages: 7.4 REB means "around 7". Compare with a prop line.
 - '-' = fewer than {MIN_PRIOR_GAMES} games of history, so no prediction.
{'-' * 110}""")


# =====================================================================
# Prompts
# =====================================================================
def ask_team(predictor, prompt):
    while True:
        text = input(prompt)
        low = text.strip().lower()
        if low in {"q", "quit", "exit"}:
            return None
        if low in {"list", "?"}:
            for n in sorted(predictor.team_ids):
                print(f"  {predictor.team_abbr[n]:>4}  {n}")
            continue
        name, options = predictor.resolve_team(text)
        if name:
            print(f"  -> {name}")
            return name
        if options:
            print("  Did you mean: " + ", ".join(options))
        else:
            print("  Team not found. Type a name, city or abbreviation (Celtics, Boston, BOS) or 'list'.")


def ask_date():
    while True:
        text = input("Game date YYYY-MM-DD [Enter = today]: ").strip()
        if not text:
            return pd.Timestamp.today().normalize()
        try:
            return pd.Timestamp(text).normalize()
        except ValueError:
            print("  Invalid date, use YYYY-MM-DD.")


def main():
    ap = argparse.ArgumentParser(description="Predict NBA player rebounds for a matchup.")
    ap.add_argument("--refresh", action="store_true", help="re-download all data (ignore cache)")
    ap.add_argument("--no-importance", action="store_true", help="skip the feature-importance printout")
    args = ap.parse_args()

    pl, bio = load_data(args.refresh)
    print(f"Player-games: {len(pl):,} | players: {pl['PLAYER_ID'].nunique()} | "
          f"seasons: {', '.join(sorted(pl['SEASON'].unique()))}")

    print("Building features ...")
    t0 = time.time()
    team_games = make_team_games(pl)
    data = build_dataset(pl, team_games, bio)
    features = feature_list(data)
    train_df = data[(data["GP_PRIOR"] >= MIN_PRIOR_GAMES) & data["REB"].notna()
                    & data[f"OPP_REB_ALLOWED_L{TEAM_WINDOW}"].notna()]
    print(f"  {len(features)} features, {len(train_df):,} training rows ({time.time() - t0:.0f}s)")

    model, model_name = train(train_df, features, show_importance=not args.no_importance)
    predictor = Predictor(pl, bio, team_games, features, model)

    print("\nEnter teams by name, city or abbreviation (e.g. 'Celtics', 'Boston', 'BOS').")
    print("Type 'list' to see all teams, 'q' to quit.")
    while True:
        print()
        home = ask_team(predictor, "Home team: ")
        if home is None:
            break
        away = ask_team(predictor, "Away team: ")
        if away is None:
            break
        if home == away:
            print("  Pick two different teams.")
            continue
        game_date = ask_date()
        exclude = [x.strip() for x in input(
            "Players OUT tonight, comma-separated, last names OK [Enter = none]: ").split(",") if x.strip()]

        print("\nPulling rosters and predicting ...")
        data_pred, excluded, unmatched = predictor.predict(home, away, game_date, exclude)
        if excluded:
            print("  Marked OUT: " + ", ".join(f"{n} ({t})" for t, n in excluded))
        if unmatched:
            print("  Not found on either roster (ignored): " + ", ".join(unmatched))
        print(f"\nModel: {model_name}")
        print_team(data_pred, home, "HOME", game_date, excluded)
        print_team(data_pred, away, "AWAY", game_date, excluded)
        print_legend()

        if input("\nPredict another matchup? [Y/n]: ").strip().lower() in {"n", "no", "q"}:
            break
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")
