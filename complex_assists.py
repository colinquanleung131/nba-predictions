#!/usr/bin/env python3
"""
NBA assist predictions for every player in a matchup.

Usage:
    python complex_assists.py --home Celtics --away Knicks --date 2026-12-15 --out "tatum, brunson"
    python complex_assists.py --refresh ...    # re-download the box scores first

From code (this is what the Streamlit site calls):
    import complex_assists as ca
    bundle = ca.build_model()                       # train once
    data, excluded, unmatched = bundle.predictor.predict(home, away, game_date, ["tatum"])

Main predictor
  Assists the OPPONENT ALLOWS: per game, per 100 possessions, the share of made shots it lets be assisted,
  and assists it allows to each position (guards / forwards / centers), over the last 15 games, the last 5
  and the season. Only games BEFORE each game are used, so nothing from the future leaks into training.

Other assist features
  - player form: assists last 3/5/10/20 games, weighted average, median, spread, season, per 36 minutes
  - player playmaking rates: AST% (share of teammates' made shots he assisted while on the floor),
    share of team assists, usage, turnovers and assist-to-turnover ratio, minutes and minute stability
  - team style: assists per game / per 100 possessions, assisted share of makes, FG% and 3PT% (assists
    need made shots), pace
  - missing and active players: assists, usage and minutes of regulars who are OUT; how much of the team's
    assist load is missing and the player's share of it (usage redistribution when playmakers sit);
    regulars missing on the OPPONENT (a thinner defense allows more)
  - schedule: rest days and back-to-backs for the player and both teams, home / away
  - a formula estimate: player's assist share x tonight's expected team assists (team rate blended with the
    opponent's assists allowed, scaled to the expected pace), boosted for missing playmakers
"""

import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd

import complex_rebounds as cr   # shared data download / cache, helpers and roster lookup

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import RidgeCV, PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ---------------- CONFIG ----------------
MIN_PRIOR_GAMES = 3        # a player needs this many past games to be predicted
TEAM_WINDOW = 15           # main rolling window (games) for team / opponent context
SHORT_WINDOW = 5           # recent-form window for the opponent's assists allowed
RANDOM_STATE = 42
INACTIVE_DAYS = 14
POS_GROUPS = ("G", "F", "C")
# ----------------------------------------

grp_prev, grp_roll, safe_div, norm_name = cr.grp_prev, cr.grp_roll, cr.safe_div, cr.norm_name


def primary_pos(pos):
    """'G-F' -> 'G', 'C-F' -> 'C', missing -> 'F'."""
    p = str(pos or "").strip().upper()[:1]
    return p if p in POS_GROUPS else "F"


# =====================================================================
# Team-game table
# =====================================================================
SUM_COLS = ["MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "PTS"]


def make_team_games(pl, bio):
    """One row per team per game with team totals, opponent totals (O_*) and assists by position group."""
    keys = ["SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "OPP_TEAM_ID", "HOME"]
    tg = pl.groupby(keys, as_index=False)[SUM_COLS].sum()

    pos = pl[["GAME_ID", "TEAM_ID", "PLAYER_ID", "AST"]].merge(bio[["PLAYER_ID", "POSITION"]], on="PLAYER_ID",
                                                               how="left")
    pos["PG"] = pos["POSITION"].map(primary_pos)
    by_pos = pos.pivot_table(index=["GAME_ID", "TEAM_ID"], columns="PG", values="AST", aggfunc="sum",
                             fill_value=0).reindex(columns=list(POS_GROUPS), fill_value=0)
    by_pos.columns = [f"AST_{g}" for g in by_pos.columns]
    tg = tg.merge(by_pos.reset_index(), on=["GAME_ID", "TEAM_ID"], how="left")

    cols = SUM_COLS + [f"AST_{g}" for g in POS_GROUPS]
    opp = tg[["GAME_ID", "TEAM_ID"] + cols].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", **{c: f"O_{c}" for c in cols}})
    return tg.merge(opp, on=["GAME_ID", "OPP_TEAM_ID"], how="left")


TEAM_CTX = ["AST", "AST_PER100", "AST_RATE", "FGM", "FG_PCT", "FG3_PCT", "FG3A_RATE", "TOV", "POSS",
            "AST_ALLOWED", "AST_ALLOWED_PER100", "AST_RATE_ALLOWED", "FGM_ALLOWED", "FG_PCT_ALLOWED",
            "TOV_FORCED", "STL"] + [f"AST_ALLOWED_{g}" for g in POS_GROUPS]
SHORT_CTX = ["AST", "AST_ALLOWED", "AST_ALLOWED_PER100", "POSS"]


def team_features(tg):
    """Per-game team stats, then pre-game rolling (last 15, last 5) and season-to-date averages."""
    tg = tg.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    tg["POSS"] = 0.5 * ((tg["FGA"] - tg["OREB"] + tg["TOV"] + 0.44 * tg["FTA"])
                        + (tg["O_FGA"] - tg["O_OREB"] + tg["O_TOV"] + 0.44 * tg["O_FTA"]))
    tg["AST_PER100"] = 100 * safe_div(tg["AST"], tg["POSS"])
    tg["AST_RATE"] = safe_div(tg["AST"], tg["FGM"])
    tg["FG_PCT"] = safe_div(tg["FGM"], tg["FGA"])
    tg["FG3_PCT"] = safe_div(tg["FG3M"], tg["FG3A"])
    tg["FG3A_RATE"] = safe_div(tg["FG3A"], tg["FGA"])
    tg["AST_ALLOWED"] = tg["O_AST"]
    tg["AST_ALLOWED_PER100"] = 100 * safe_div(tg["O_AST"], tg["POSS"])
    tg["AST_RATE_ALLOWED"] = safe_div(tg["O_AST"], tg["O_FGM"])
    tg["FGM_ALLOWED"] = tg["O_FGM"]
    tg["FG_PCT_ALLOWED"] = safe_div(tg["O_FGM"], tg["O_FGA"])
    tg["TOV_FORCED"] = tg["O_TOV"]
    for g in POS_GROUPS:
        tg[f"AST_ALLOWED_{g}"] = tg[f"O_AST_{g}"]

    team, tszn = [tg["TEAM_ID"]], [tg["TEAM_ID"], tg["SEASON"]]
    feats = {}
    for c in TEAM_CTX:
        feats[f"{c}_L{TEAM_WINDOW}"] = grp_roll(grp_prev(tg[c], team), team, TEAM_WINDOW)
        feats[f"{c}_SZN"] = grp_roll(grp_prev(tg[c], tszn), tszn)
    for c in SHORT_CTX:
        feats[f"{c}_L{SHORT_WINDOW}"] = grp_roll(grp_prev(tg[c], team), team, SHORT_WINDOW)
    rest = tg.groupby("TEAM_ID", sort=False)["GAME_DATE"].diff().dt.days
    feats["REST"] = rest.clip(0, 7).fillna(7)
    feats["B2B"] = (rest == 1).astype(int)
    feats["GP"] = tg.groupby(["TEAM_ID", "SEASON"], sort=False).cumcount()
    tg = pd.concat([tg, pd.DataFrame(feats)], axis=1)

    # league-average assists per team-game, from earlier dates of the same season
    played = tg[tg["AST"].notna()]
    daily = played.groupby(["SEASON", "GAME_DATE"])["AST"].agg(["sum", "count"]).reset_index()
    daily = daily.sort_values(["SEASON", "GAME_DATE"])
    daily["cs"] = daily.groupby("SEASON")["sum"].cumsum()
    daily["cn"] = daily.groupby("SEASON")["count"].cumsum()
    tg = tg.sort_values("GAME_DATE")
    out = []
    for season, g in tg.groupby("SEASON", sort=False):
        d = daily[daily["SEASON"] == season][["GAME_DATE", "cs", "cn"]]
        m = pd.merge_asof(g, d, on="GAME_DATE", allow_exact_matches=False)
        m["LG_AST"] = m["cs"] / m["cn"]
        out.append(m.drop(columns=["cs", "cn"]))
    tg = pd.concat(out, ignore_index=True)
    return tg


def team_ctx_cols():
    return ([f"{c}_L{TEAM_WINDOW}" for c in TEAM_CTX] + [f"{c}_SZN" for c in TEAM_CTX]
            + [f"{c}_L{SHORT_WINDOW}" for c in SHORT_CTX] + ["REST", "B2B"])


# =====================================================================
# Teammate availability
# =====================================================================
def teammate_absence(rows):
    """
    For each team game: season-average assists, usage and minutes of regulars (played in one of the team's
    previous 5 games) who are NOT playing. For each player: games missed in the team's previous 10.
    """
    team_out, player_out = [], []
    for (season, team_id), g in rows.groupby(["SEASON", "TEAM_ID"], sort=False):
        order = (g[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
                 .sort_values(["GAME_DATE", "GAME_ID"])["GAME_ID"].tolist())
        active = g.pivot_table(index="GAME_ID", columns="PLAYER_ID", values="ACTIVE",
                               aggfunc="max").reindex(order).fillna(0).astype(bool)

        def avg(col):
            v = g.pivot_table(index="GAME_ID", columns="PLAYER_ID", values=col,
                              aggfunc="sum").reindex(index=order, columns=active.columns)
            return v.expanding().mean().shift(1).ffill()

        ast_avg, min_avg, use_avg = avg("AST"), avg("MIN"), avg("USE")
        regular = active.astype(float).rolling(5, min_periods=1).max().shift(1).fillna(0).astype(bool)
        missing = regular & ~active
        # the regular's season assists, as a share of the whole regular rotation's assists
        team_ast = ast_avg.where(regular).sum(axis=1)

        team_out.append(pd.DataFrame({
            "GAME_ID": order, "TEAM_ID": team_id,
            "MISSING_AST": ast_avg.where(missing).sum(axis=1).values,
            "MISSING_MIN": min_avg.where(missing).sum(axis=1).values,
            "MISSING_USE": use_avg.where(missing).sum(axis=1).values,
            "MISSING_AST_TOP": ast_avg.where(missing).max(axis=1).fillna(0).values,
            "MISSING_AST_SHARE": safe_div(ast_avg.where(missing).sum(axis=1), team_ast).fillna(0).values,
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
def build_dataset(rows, tgf, bio):
    """
    rows: player-game rows (history + optional GAME_ID == 'PRED' rows with NaN stats).
    tgf: team_features() output (history + optional PRED rows).
    Every feature uses only games before the row's game.
    """
    ctx = team_ctx_cols()
    W, S = TEAM_WINDOW, SHORT_WINDOW
    df = rows.drop(columns=[c for c in ["POSITION", "HEIGHT", "HEIGHT_IN", "WEIGHT_LB", "IS_C", "IS_F", "IS_G"]
                            if c in rows.columns])
    game_tot = tgf[["GAME_ID", "TEAM_ID", "MIN", "FGM", "FGA", "FTA", "TOV", "AST"]].rename(
        columns={"MIN": "T_MIN", "FGM": "T_FGM", "FGA": "T_FGA", "FTA": "T_FTA", "TOV": "T_TOV", "AST": "T_AST"})
    df = df.merge(game_tot, on=["GAME_ID", "TEAM_ID"], how="left")
    df = df.merge(tgf[["GAME_ID", "TEAM_ID", "LG_AST"] + ctx].rename(
        columns={c: f"TM_{c}" for c in ctx + ["LG_AST"]}),
                  on=["GAME_ID", "TEAM_ID"], how="left")
    df = df.merge(tgf[["GAME_ID", "TEAM_ID"] + ctx].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", **{c: f"OPP_{c}" for c in ctx}}), on=["GAME_ID", "OPP_TEAM_ID"],
        how="left")

    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    P, PS = [df["PLAYER_ID"]], [df["PLAYER_ID"], df["SEASON"]]
    f = {}

    # per-game derived stats
    df["USE"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV"]          # possessions used
    floor_share = safe_div(df["MIN"], df["T_MIN"] / 5)
    df["MATE_FGM_ON"] = (floor_share * df["T_FGM"] - df["FGM"]).clip(lower=0)   # teammates' makes while on floor
    df["TEAM_USE_ON"] = floor_share * (df["T_FGA"] + 0.44 * df["T_FTA"] + df["T_TOV"])
    df["AST_SHARE"] = safe_div(df["AST"], df["T_AST"])

    # --- recent form ---
    for c, wins in {"AST": (3, 5, 10, 20), "MIN": (3, 5, 10), "TOV": (10,), "PTS": (10,),
                    "FGA": (10,), "USE": (10,)}.items():
        prev = grp_prev(df[c], P)
        for w in wins:
            f[f"{c}_L{w}"] = grp_roll(prev, P, w)
        if c in ("AST", "MIN"):
            f[f"{c}_EWM"] = grp_roll(prev, P, span=8)
    prev_ast = grp_prev(df["AST"], P)
    f["AST_MED10"] = grp_roll(prev_ast, P, 10, "median")
    f["AST_SD10"] = grp_roll(prev_ast, P, 10, "std", minp=2)
    f["AST_MAX10"] = grp_roll(prev_ast, P, 10, "max")
    f["MIN_SD10"] = grp_roll(grp_prev(df["MIN"], P), P, 10, "std", minp=2)

    # --- season averages and per-36 ---
    smin = grp_prev(df["MIN"], PS)
    f["MIN_SZN"] = grp_roll(smin, PS)
    sast = grp_prev(df["AST"], PS)
    f["AST_SZN"] = grp_roll(sast, PS)
    f["AST_PER36_SZN"] = 36 * safe_div(grp_roll(sast, PS, how="sum"), grp_roll(smin, PS, how="sum"))
    pmin = grp_prev(df["MIN"], P)
    f["AST_PER36_L10"] = 36 * safe_div(grp_roll(prev_ast, P, 10, "sum"), grp_roll(pmin, P, 10, "sum"))

    # --- playmaking rates (sum-based so one odd night doesn't dominate) ---
    for tag, keys, kw in [("L20", P, dict(window=20)), ("SZN", PS, {})]:
        a = grp_roll(grp_prev(df["AST"], keys), keys, how="sum", **kw)
        f[f"AST_PCT_{tag}"] = safe_div(a, grp_roll(grp_prev(df["MATE_FGM_ON"], keys), keys, how="sum", **kw))
        f[f"USG_{tag}"] = safe_div(grp_roll(grp_prev(df["USE"], keys), keys, how="sum", **kw),
                                   grp_roll(grp_prev(df["TEAM_USE_ON"], keys), keys, how="sum", **kw))
        f[f"AST_TOV_{tag}"] = safe_div(a, grp_roll(grp_prev(df["TOV"], keys), keys, how="sum", **kw) + 1)
    f["AST_SHARE_L10"] = grp_roll(grp_prev(df["AST_SHARE"], P), P, 10)
    f["AST_SHARE_SZN"] = grp_roll(grp_prev(df["AST_SHARE"], PS), PS)

    # --- schedule ---
    rest = df.groupby("PLAYER_ID", sort=False)["GAME_DATE"].diff().dt.days
    f["REST_DAYS"] = rest.clip(0, 10).fillna(10)
    f["P_B2B"] = (rest == 1).astype(int)
    f["LONG_LAYOFF"] = (rest > 10).astype(int)
    f["GP_PRIOR"] = df.groupby("PLAYER_ID", sort=False).cumcount()
    f["GP_SZN"] = df.groupby(["PLAYER_ID", "SEASON"], sort=False).cumcount()
    df = pd.concat([df, pd.DataFrame(f, index=df.index)], axis=1)

    # --- missing / active players, on both teams ---
    team_abs, player_abs = teammate_absence(df)
    df = df.merge(team_abs, on=["GAME_ID", "TEAM_ID"], how="left")
    df = df.merge(player_abs, on=["GAME_ID", "TEAM_ID", "PLAYER_ID"], how="left")
    opp_abs = team_abs[["GAME_ID", "TEAM_ID", "MISSING_MIN", "MISSING_USE"]].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", "MISSING_MIN": "OPP_MISSING_MIN", "MISSING_USE": "OPP_MISSING_USE"})
    df = df.merge(opp_abs, on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    # --- position, and assists the opponent allows to that position ---
    df = df.merge(bio, on="PLAYER_ID", how="left")
    df["POS_GROUP"] = df["POSITION"].map(primary_pos)
    for side in ("OPP", "TM"):
        for win in (f"L{W}", "SZN"):
            df[f"{side}_AST_ALLOWED_POS_{win}"] = np.select(
                [df["POS_GROUP"] == g for g in POS_GROUPS],
                [df[f"{side}_AST_ALLOWED_{g}_{win}"] for g in POS_GROUPS], np.nan)

    # --- matchup: the opponent's assists allowed is the anchor ---
    df["EXP_POSS"] = (df[f"TM_POSS_L{W}"] + df[f"OPP_POSS_L{W}"]) / 2
    df["EXP_TEAM_AST"] = (df[f"TM_AST_L{W}"] + df[f"OPP_AST_ALLOWED_L{W}"]) / 2
    df["EXP_TEAM_AST_PACE"] = (df[f"TM_AST_PER100_L{W}"] + df[f"OPP_AST_ALLOWED_PER100_L{W}"]) / 2 \
        * df["EXP_POSS"] / 100
    df["OPP_AST_ALLOWED_VS_LG"] = df[f"OPP_AST_ALLOWED_L{W}"] - df["TM_LG_AST"]
    df["OPP_AST_ALLOWED_TREND"] = df[f"OPP_AST_ALLOWED_L{S}"] - df[f"OPP_AST_ALLOWED_L{W}"]
    df["OPP_POS_ALLOWED_VS_LG"] = df[f"OPP_AST_ALLOWED_POS_L{W}"] - df[f"TM_AST_ALLOWED_POS_SZN"]
    df["TM_RATE_X_OPP_RATE"] = df[f"TM_AST_RATE_L{W}"] * df[f"OPP_AST_RATE_ALLOWED_L{W}"]

    # player's share x tonight's team assists, with the missing playmakers' share handed out
    share = df["AST_SHARE_L10"].fillna(df["AST_SHARE_SZN"])
    boost = 1 / (1 - df["MISSING_AST_SHARE"].clip(0, 0.6))
    df["FORMULA_AST"] = share * df["EXP_TEAM_AST_PACE"]
    df["FORMULA_AST_ADJ"] = df["FORMULA_AST"] * boost
    df["FORMULA_AST_PCT"] = (df["AST_PCT_L20"].fillna(df["AST_PCT_SZN"])
                             * (df["MIN_EWM"] / 48) * 4 / 5 * df["EXP_TEAM_AST_PACE"]
                             / df[f"TM_AST_RATE_L{W}"]) * boost
    df["MISSING_AST_X_SHARE"] = df["MISSING_AST"] * share
    df["MISSING_USE_X_USG"] = df["MISSING_USE"] * df["USG_L20"].fillna(df["USG_SZN"])
    df["MISSING_MIN_X_MIN"] = df["MISSING_MIN"] * df["MIN_EWM"] / 240
    df["AST_L10_X_OPP_VS_LG"] = df["AST_L10"] * safe_div(df[f"OPP_AST_ALLOWED_L{W}"], df["TM_LG_AST"])
    return df


def feature_list(df):
    W, S = TEAM_WINDOW, SHORT_WINDOW
    player = ["AST_L3", "AST_L5", "AST_L10", "AST_L20", "AST_EWM", "AST_MED10", "AST_SD10", "AST_MAX10",
              "AST_SZN", "AST_PER36_SZN", "AST_PER36_L10", "MIN_L3", "MIN_L5", "MIN_L10", "MIN_EWM", "MIN_SZN",
              "MIN_SD10", "TOV_L10", "PTS_L10", "FGA_L10", "USE_L10",
              "AST_PCT_L20", "AST_PCT_SZN", "USG_L20", "USG_SZN", "AST_TOV_L20", "AST_TOV_SZN",
              "AST_SHARE_L10", "AST_SHARE_SZN", "HEIGHT_IN", "IS_C", "IS_F", "IS_G"]
    game = ["HOME", "REST_DAYS", "P_B2B", "LONG_LAYOFF", "GP_PRIOR", "GP_SZN", "MISSED_L10",
            "MISSING_AST", "MISSING_MIN", "MISSING_USE", "MISSING_AST_TOP", "MISSING_AST_SHARE",
            "OPP_MISSING_MIN", "OPP_MISSING_USE", "TM_LG_AST"]
    tm = ([f"TM_{c}_L{W}" for c in ["AST", "AST_PER100", "AST_RATE", "FGM", "FG_PCT", "FG3_PCT", "FG3A_RATE",
                                    "TOV", "POSS"]]
          + [f"TM_{c}_SZN" for c in ["AST", "AST_RATE", "FG_PCT", "POSS"]]
          + [f"TM_AST_L{S}", "TM_REST", "TM_B2B"])
    opp = ([f"OPP_{c}_L{W}" for c in TEAM_CTX] + [f"OPP_{c}_SZN" for c in TEAM_CTX]
           + [f"OPP_{c}_L{S}" for c in SHORT_CTX] + ["OPP_REST", "OPP_B2B",
                                                     f"OPP_AST_ALLOWED_POS_L{W}", "OPP_AST_ALLOWED_POS_SZN"])
    inter = ["EXP_POSS", "EXP_TEAM_AST", "EXP_TEAM_AST_PACE", "OPP_AST_ALLOWED_VS_LG", "OPP_AST_ALLOWED_TREND",
             "OPP_POS_ALLOWED_VS_LG", "TM_RATE_X_OPP_RATE", "FORMULA_AST", "FORMULA_AST_ADJ", "FORMULA_AST_PCT",
             "MISSING_AST_X_SHARE", "MISSING_USE_X_USG", "MISSING_MIN_X_MIN", "AST_L10_X_OPP_VS_LG"]
    return [c for c in player + game + tm + opp + inter if c in df.columns]


# =====================================================================
# Models
# =====================================================================
def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def hgb(**kw):
    params = dict(loss="poisson", learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=50,
                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, n_iter_no_change=40,
                  random_state=RANDOM_STATE)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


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
    }


class BlendModel:
    def __init__(self, names):
        self.names = names
        self.members = [make_candidates()[n] for n in names]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p),
            "Within 1.5 AST": np.mean(np.abs(y - p) <= 1.5)}


def train(train_df, features, show_importance=True):
    cutoff = train_df["GAME_DATE"].quantile(0.80)
    tr, te = train_df[train_df["GAME_DATE"] <= cutoff], train_df[train_df["GAME_DATE"] > cutoff]
    print(f"Model selection: train {len(tr):,} rows (through {cutoff.date()}), test {len(te):,} later rows")

    rows, preds = [], {}
    for name, col in [("Baseline: last-3 avg", "AST_L3"), ("Baseline: last-10 avg", "AST_L10"), ("Baseline: season avg", "AST_SZN"),
                      ("Baseline: formula (share x expected team AST)", "FORMULA_AST_ADJ")]:
        p = te[col].fillna(te["AST_L10"]).fillna(tr["AST"].mean())
        rows.append({"Model": name, **metrics(te["AST"], p)})
    for name, mdl in make_candidates().items():
        mdl.fit(tr[features], tr["AST"])
        preds[name] = np.clip(mdl.predict(te[features]), 0, None)
        rows.append({"Model": name, **metrics(te["AST"], preds[name])})

    ranked = sorted(preds, key=lambda n: mean_absolute_error(te["AST"], preds[n]))
    blend_names = ranked[:2]
    blend_label = f"Blend: {blend_names[0]} + {blend_names[1]}"
    preds[blend_label] = np.mean([preds[n] for n in blend_names], axis=0)
    rows.append({"Model": blend_label, **metrics(te["AST"], preds[blend_label])})

    res = pd.DataFrame(rows)
    model_rows = res[~res["Model"].str.startswith("Baseline")]
    best = model_rows.loc[model_rows["MAE"].idxmin(), "Model"]
    res["Chosen"] = np.where(res["Model"] == best, "<--", "")
    print(res.round(3).to_string(index=False))

    def new_model():
        return BlendModel(blend_names) if best == blend_label else make_candidates()[best]

    if show_importance:
        tmp = new_model().fit(tr[features], tr["AST"])
        print("\nTop features (how much test MAE gets worse when the feature is scrambled):")
        print(permutation_importance_mae(tmp, te[features], te["AST"], features).round(4).to_string(index=False))

    final = new_model().fit(train_df[features], train_df["AST"])
    print(f"\nFinal model: {best} (refit on all {len(train_df):,} rows)")
    return final, best


def permutation_importance_mae(model, X, y, features, top=15, sample=4000):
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


# =====================================================================
# Prediction
# =====================================================================
class Predictor(cr.Predictor):
    """Same team lookup and rosters as the rebounds model; assists features and model."""

    def __init__(self, pl, bio, team_games, features, model):
        super().__init__(pl, bio, team_games, features, model)

    def predict(self, home, away, game_date, exclude_terms=()):
        game_date = pd.Timestamp(game_date).normalize()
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
                pred_rows.append({"PLAYER_ID": p["PLAYER_ID"], "PLAYER_NAME": p["PLAYER_NAME"], "TEAM_ID": tid,
                                  "OPP_TEAM_ID": oid, "HOME": is_home, "SEASON": self.current_season,
                                  "GAME_DATE": game_date, "GAME_ID": "PRED", "ACTIVE": 1})
        unmatched = [t for t in terms if not any(t in norm_name(n) for _, n in excluded)]
        future = pd.DataFrame(pred_rows)

        roster_all = pd.concat(rosters.values(), ignore_index=True)
        rb = cr.clean_bio(roster_all[["PLAYER_ID", "POSITION", "HEIGHT", "WEIGHT"]])
        bio = pd.concat([self.bio[~self.bio["PLAYER_ID"].isin(rb["PLAYER_ID"])],
                         rb.combine_first(self.bio.set_index("PLAYER_ID").reindex(rb["PLAYER_ID"])
                                          .reset_index()[rb.columns])], ignore_index=True)

        # history of both teams' rostered players (excluded ones too, so their absence counts) and
        # every player who has played for either team this season (so absences are measured the same way
        # as in training)
        team_players = self.pl[self.pl["TEAM_ID"].isin(ids.values())
                               & (self.pl["SEASON"] == self.current_season)]["PLAYER_ID"]
        keep = set(roster_all["PLAYER_ID"]) | set(team_players)
        hist = self.pl[self.pl["PLAYER_ID"].isin(keep) & (self.pl["GAME_DATE"] < game_date)]
        tg_hist = self.team_games[self.team_games["GAME_DATE"] < game_date]
        tg_pred = pd.DataFrame([{"SEASON": self.current_season, "GAME_ID": "PRED", "GAME_DATE": game_date,
                                 "TEAM_ID": tid, "OPP_TEAM_ID": oid, "HOME": h} for _, tid, oid, h in sides])
        tgf = team_features(pd.concat([tg_hist, tg_pred], ignore_index=True))
        data = build_dataset(pd.concat([hist, future], ignore_index=True), tgf, bio)
        data = data[(data["GAME_ID"] == "PRED") & data["PLAYER_ID"].isin(future["PLAYER_ID"])].copy()

        data["LAST_GAME"] = data["PLAYER_ID"].map(hist.groupby("PLAYER_ID")["GAME_DATE"].max())
        ok = data["GP_PRIOR"] >= MIN_PRIOR_GAMES
        data["AST_PRED"] = np.nan
        if ok.any():
            data.loc[ok, "AST_PRED"] = np.clip(self.model.predict(data.loc[ok, self.features]), 0, None)
        data["TEAM_NAME"] = data["TEAM_ID"].map({v: k for k, v in ids.items()})
        return data, excluded, unmatched


class AssistModel:
    def __init__(self, predictor, model_name, last_date):
        self.predictor, self.model_name, self.last_date = predictor, model_name, last_date


def build_model(refresh=False, show_importance=True):
    """Load the cached box scores, build features, pick the best model, and return an AssistModel."""
    pl, bio = cr.load_data(refresh=refresh)
    t0 = time.time()
    team_games = make_team_games(pl, bio)
    tgf = team_features(team_games)
    data = build_dataset(pl, tgf, bio)
    features = feature_list(data)
    train_df = data[(data["GP_PRIOR"] >= MIN_PRIOR_GAMES) & data["AST"].notna()
                    & data[f"OPP_AST_ALLOWED_L{TEAM_WINDOW}"].notna()]
    print(f"{len(features)} features, {len(train_df):,} training rows ({time.time() - t0:.0f}s to build)")
    model, name = train(train_df, features, show_importance=show_importance)
    return AssistModel(Predictor(pl, bio, team_games, features, model), name, pl["GAME_DATE"].max())


def predict_assists(home, away, game_date, out_players=(), bundle=None):
    """
    One-call helper: returns (player predictions DataFrame, excluded [(team, name)], unmatched names).
    home / away accept a name, city or abbreviation; out_players is a list of (last) names.
    """
    bundle = bundle or build_model(show_importance=False)
    p = bundle.predictor
    teams = []
    for text in (home, away):
        name, options = p.resolve_team(text)
        if not name:
            raise ValueError(f"Team '{text}' not found" + (f"; did you mean {', '.join(options)}?" if options else ""))
        teams.append(name)
    return p.predict(teams[0], teams[1], game_date, out_players)


def main():
    ap = argparse.ArgumentParser(description="Predict NBA player assists for a matchup.")
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default today)")
    ap.add_argument("--out", default="", help="players OUT, comma-separated")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    bundle = build_model(refresh=args.refresh)
    date = pd.Timestamp(args.date or pd.Timestamp.today()).normalize()
    data, excluded, unmatched = predict_assists(args.home, args.away, date,
                                                [x.strip() for x in args.out.split(",") if x.strip()], bundle)
    if excluded:
        print("Marked OUT: " + ", ".join(f"{n} ({t})" for t, n in excluded))
    if unmatched:
        print("Not found: " + ", ".join(unmatched))
    W = TEAM_WINDOW
    for team, t in data.groupby("TEAM_NAME"):
        t = t.sort_values("AST_PRED", ascending=False)
        r = t.iloc[0]
        print(f"\n{team}: predicted AST {t['AST_PRED'].sum():.1f} | opponent allows {r[f'OPP_AST_ALLOWED_L{W}']:.1f}"
              f" AST/g (last {W}) | expected team AST {r['EXP_TEAM_AST_PACE']:.1f}")
        print(t[["PLAYER_NAME", "MIN_L3", "AST_PRED", "AST_L3", "AST_SZN"]].round(1).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(1)
