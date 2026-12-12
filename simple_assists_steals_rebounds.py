#!/usr/bin/env python3
"""
https://github.com/swar/nba_api - repo with the api req and data

NBA player prop predictions: rebounds, assists, and steals.

Usage (VS Code terminal):
    pip install nba_api scikit-learn pandas numpy
    python nba_player_props.py              # uses cached data when available
    python nba_player_props.py --refresh    # re-download everything from stats.nba.com

The script:
  1. pulls team season stats (df_season) plus opponent and advanced team stats,
  2. pulls every player box score for the chosen seasons,
  3. builds pre-game features (rolling averages, per-36 rates, rest, team/opponent context),
  4. trains 3 separate models (REB, AST, STL), choosing the best of
     Ridge / Poisson GLM / gradient boosting for each by time-based holdout MAE,
  5. prompts you for two teams and prints each rostered player's predictions.
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

try:
    from nba_api.stats.endpoints import LeagueDashTeamStats, LeagueGameLog, CommonTeamRoster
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
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# ---------------- CONFIG ----------------
SEASONS = ["2025-26", "2026-27"]   # training seasons, oldest -> newest (last = current season)
SEASON_TYPE = "Regular Season"
TARGETS = ["REB", "AST", "STL"]
MIN_PRIOR_GAMES = 3                # a player needs this many past games to be used / predicted
REQUEST_SLEEP = 0.8                # pause between API calls (stats.nba.com rate-limits)
RANDOM_STATE = 42
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nba_cache")
CURRENT_SEASON_CACHE_HOURS = 12    # re-download the current season if the cache is older than this
# ----------------------------------------


# =====================================================================
# Data download (with on-disk cache)
# =====================================================================
def fetch(endpoint_cls, retries=3, **kwargs):
    """Call an nba_api endpoint with retries and a polite pause. Returns the endpoint object."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            result = endpoint_cls(timeout=60, **kwargs)
            time.sleep(REQUEST_SLEEP)
            return result
        except Exception as e:  # timeouts are common on stats.nba.com
            last_err = e
            print(f"  {endpoint_cls.__name__} failed (attempt {attempt}/{retries}): {e}")
            time.sleep(3 * attempt)
    raise last_err


def cached(name, season, is_current, refresh, loader):
    """Load a DataFrame from the cache, or call loader() and save it."""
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


def get_team_season_stats(season):
    # season totals (the original df_season pull)
    base = fetch(LeagueDashTeamStats, season=season,
                 season_type_all_star=SEASON_TYPE).get_data_frames()[0]
    if base.empty:
        return base
    base["AVG_PTS"] = base["PTS"] / base["GP"]
    for c in ["REB", "OREB", "DREB", "AST", "STL", "TOV", "FGA", "FG3A", "FTA", "BLK"]:
        base[f"{c}_PG"] = base[c] / base["GP"]

    # what each team allows its opponents (per game)
    try:
        opp = fetch(LeagueDashTeamStats, season=season, season_type_all_star=SEASON_TYPE,
                    measure_type_detailed_defense="Opponent",
                    per_mode_detailed="PerGame").get_data_frames()[0]
        opp_map = {"OPP_REB": "REB_ALLOWED", "OPP_OREB": "OREB_ALLOWED", "OPP_DREB": "DREB_ALLOWED",
                   "OPP_AST": "AST_ALLOWED", "OPP_STL": "STL_ALLOWED", "OPP_TOV": "TOV_FORCED",
                   "OPP_FGA": "FGA_ALLOWED", "OPP_FG_PCT": "FG_PCT_ALLOWED"}
        keep = ["TEAM_ID"] + [c for c in opp_map if c in opp.columns]
        base = base.merge(opp[keep].rename(columns=opp_map), on="TEAM_ID", how="left")
    except Exception as e:
        print("  Opponent stats unavailable:", e)

    # pace and advanced stats
    try:
        adv = fetch(LeagueDashTeamStats, season=season, season_type_all_star=SEASON_TYPE,
                    measure_type_detailed_defense="Advanced",
                    per_mode_detailed="PerGame").get_data_frames()[0]
        adv_cols = ["PACE", "OFF_RATING", "DEF_RATING", "AST_PCT", "OREB_PCT",
                    "DREB_PCT", "REB_PCT", "TM_TOV_PCT"]
        keep = ["TEAM_ID"] + [c for c in adv_cols if c in adv.columns]
        base = base.merge(adv[keep], on="TEAM_ID", how="left")
    except Exception as e:
        print("  Advanced stats unavailable:", e)

    base["SEASON"] = season
    return base


def get_player_logs(season):
    lg = fetch(LeagueGameLog, season=season, season_type_all_star=SEASON_TYPE,
               player_or_team_abbreviation="P").get_data_frames()[0]
    lg["SEASON"] = season
    return lg


def to_minutes(x):
    """Minutes can come back as a number or as 'MM:SS'."""
    if isinstance(x, str) and ":" in x:
        m, s = x.split(":")[:2]
        return float(m) + float(s) / 60
    return pd.to_numeric(x, errors="coerce")


def load_data(refresh):
    team_frames, log_frames = [], []
    for i, s in enumerate(SEASONS):
        is_current = i == len(SEASONS) - 1
        print(f"Loading {s} ...")
        try:
            t = cached("team", s, is_current, refresh, lambda: get_team_season_stats(s))
            lg = cached("players", s, is_current, refresh, lambda: get_player_logs(s))
            if len(t) and len(lg):
                team_frames.append(t)
                log_frames.append(lg)
            else:
                print(f"  No data for {s}, skipping.")
        except Exception as e:
            print(f"  Skipping {s}: {e}")
    if not team_frames:
        sys.exit("No data could be downloaded. Check your internet connection and try again.")

    team_ctx = pd.concat(team_frames, ignore_index=True)
    player_logs = pd.concat(log_frames, ignore_index=True)

    player_logs["GAME_DATE"] = pd.to_datetime(player_logs["GAME_DATE"])
    player_logs["MIN"] = player_logs["MIN"].apply(to_minutes)
    player_logs = player_logs[player_logs["MIN"] > 0].copy()
    player_logs["HOME"] = player_logs["MATCHUP"].str.contains("vs.", regex=False).astype(int)

    # opponent TEAM_ID = the other team in the same GAME_ID
    gt = player_logs[["GAME_ID", "TEAM_ID"]].drop_duplicates()
    gt = gt.merge(gt, on="GAME_ID", suffixes=("", "_OTHER"))
    gt = gt[gt["TEAM_ID"] != gt["TEAM_ID_OTHER"]].rename(columns={"TEAM_ID_OTHER": "OPP_TEAM_ID"})
    player_logs = player_logs.merge(gt, on=["GAME_ID", "TEAM_ID"], how="left")
    return team_ctx, player_logs


# =====================================================================
# Features
# =====================================================================
ROLL_STATS = ["MIN", "REB", "OREB", "DREB", "AST", "STL", "TOV", "PTS", "FGA", "FG3A", "FTA", "BLK", "PF"]
KEY_STATS = ["MIN", "REB", "AST", "STL"]
ALL_CTX_COLS = [
    "W_PCT", "PACE", "OFF_RATING", "DEF_RATING",
    "REB_PG", "OREB_PG", "DREB_PG", "AST_PG", "STL_PG", "TOV_PG", "FGA_PG", "FG3A_PG", "FG_PCT",
    "OREB_PCT", "DREB_PCT", "REB_PCT", "AST_PCT", "TM_TOV_PCT",
    "REB_ALLOWED", "OREB_ALLOWED", "DREB_ALLOWED", "AST_ALLOWED", "STL_ALLOWED",
    "TOV_FORCED", "FGA_ALLOWED", "FG_PCT_ALLOWED",
]


def _roll(grouped, window):
    return grouped.transform(lambda s: s.rolling(window, min_periods=1).mean())


def build_features(logs, team_ctx, ctx_cols):
    """Each row's features use only games BEFORE that row (shift(1)), so there is no leakage."""
    df = logs.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    pid, szn = df["PLAYER_ID"], df["SEASON"]
    by_player = df.groupby("PLAYER_ID", sort=False)
    by_pszn = df.groupby(["PLAYER_ID", "SEASON"], sort=False)
    f = {}

    # recent form (crosses season boundaries)
    for c in ROLL_STATS:
        g = by_player[c].shift(1).groupby(pid)
        f[f"{c}_L10"] = _roll(g, 10)
        if c in KEY_STATS:
            f[f"{c}_L5"] = _roll(g, 5)
            f[f"{c}_EWM"] = g.transform(lambda s: s.ewm(span=8, min_periods=1).mean())
    f["MIN_SD10"] = by_player["MIN"].shift(1).groupby(pid).transform(
        lambda s: s.rolling(10, min_periods=2).std())

    # season to date
    prev_min = by_pszn["MIN"].shift(1)
    sum_min = prev_min.groupby([pid, szn]).transform(lambda s: s.expanding().sum())
    for c in ["REB", "AST", "STL", "OREB", "DREB"]:
        g = by_pszn[c].shift(1).groupby([pid, szn])
        f[f"{c}_SZN"] = g.transform(lambda s: s.expanding().mean())
        f[f"{c}_PER36"] = g.transform(lambda s: s.expanding().sum()) / sum_min.replace(0, np.nan) * 36
    f["MIN_SZN"] = prev_min.groupby([pid, szn]).transform(lambda s: s.expanding().mean())

    # game context
    rest = by_player["GAME_DATE"].diff().dt.days
    f["REST_DAYS"] = rest.clip(0, 7).fillna(7)
    f["B2B"] = (rest == 1).astype(int)
    f["GP_PRIOR"] = by_player.cumcount()
    f["GP_SZN"] = by_pszn.cumcount()

    df = pd.concat([df, pd.DataFrame(f)], axis=1)

    # team & opponent context from df_season
    ctx = team_ctx[["SEASON", "TEAM_ID"] + ctx_cols]
    df = df.merge(ctx.rename(columns={c: f"TM_{c}" for c in ctx_cols}),
                  on=["SEASON", "TEAM_ID"], how="left")
    df = df.merge(ctx.rename(columns={"TEAM_ID": "OPP_TEAM_ID", **{c: f"OPP_{c}" for c in ctx_cols}}),
                  on=["SEASON", "OPP_TEAM_ID"], how="left")
    return df


def feature_list(ctx_cols):
    player = ([f"{c}_L10" for c in ROLL_STATS]
              + [f"{c}_{w}" for c in KEY_STATS for w in ("L5", "EWM")]
              + ["MIN_SD10", "MIN_SZN"]
              + [f"{c}_{w}" for c in ["REB", "AST", "STL", "OREB", "DREB"] for w in ("SZN", "PER36")])
    game = ["HOME", "REST_DAYS", "B2B", "GP_PRIOR", "GP_SZN"]
    ctx = [f"TM_{c}" for c in ctx_cols] + [f"OPP_{c}" for c in ctx_cols]
    return player + game + ctx


# =====================================================================
# Models
# =====================================================================
def _log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def make_candidates():
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 12))),
        # log-link model -> log1p the (non-negative) inputs so effects are multiplicative and stable
        "PoissonGLM": make_pipeline(SimpleImputer(strategy="median"),
                                    FunctionTransformer(_log1p_nonneg), StandardScaler(),
                                    PoissonRegressor(alpha=1e-2, max_iter=3000)),
        "HistGB-Poisson": HistGradientBoostingRegressor(
            loss="poisson", learning_rate=0.05, max_iter=500, max_leaf_nodes=31,
            min_samples_leaf=50, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30, random_state=RANDOM_STATE),
    }


def train_models(train_df, features):
    cutoff = train_df["GAME_DATE"].quantile(0.80)
    tr = train_df[train_df["GAME_DATE"] <= cutoff]
    te = train_df[train_df["GAME_DATE"] > cutoff]
    print(f"\nModel selection: train {len(tr):,} rows (through {cutoff.date()}), test {len(te):,} rows")

    results, best = [], {}
    for target in TARGETS:
        base_pred = te[f"{target}_L10"].fillna(tr[target].mean())
        results.append((target, "Baseline (L10 avg)", mean_absolute_error(te[target], base_pred),
                        mean_squared_error(te[target], base_pred) ** 0.5, r2_score(te[target], base_pred)))
        scores = {}
        for name, mdl in make_candidates().items():
            print(f"  fitting {target} / {name} ...", end="\r")
            mdl.fit(tr[features], tr[target])
            p = np.clip(mdl.predict(te[features]), 0, None)
            scores[name] = mean_absolute_error(te[target], p)
            results.append((target, name, scores[name],
                            mean_squared_error(te[target], p) ** 0.5, r2_score(te[target], p)))
        best[target] = min(scores, key=scores.get)

    res = pd.DataFrame(results, columns=["Target", "Model", "MAE", "RMSE", "R2"])
    res["Chosen"] = [("<--" if best[t] == m else "") for t, m in zip(res["Target"], res["Model"])]
    print(" " * 60)
    print(res.round(3).to_string(index=False))

    models = {}
    for target in TARGETS:
        mdl = make_candidates()[best[target]]
        mdl.fit(train_df[features], train_df[target])
        models[target] = mdl
    print("\nFinal models (refit on all data): "
          + ", ".join(f"{t}={best[t]}" for t in TARGETS))
    return models


# =====================================================================
# Prediction
# =====================================================================
class Predictor:
    def __init__(self, team_ctx, player_logs, ctx_cols, features, models):
        self.team_ctx, self.player_logs = team_ctx, player_logs
        self.ctx_cols, self.features, self.models = ctx_cols, features, models
        self.current_season = team_ctx["SEASON"].iloc[-1]
        cur = team_ctx[team_ctx["SEASON"] == self.current_season]
        self.team_ids = dict(zip(cur["TEAM_NAME"], cur["TEAM_ID"]))
        abbr = {t["id"]: t["abbreviation"] for t in static_teams.get_teams()}
        self.team_abbr = {name: abbr.get(tid, "") for name, tid in self.team_ids.items()}
        self._roster_cache = {}

    def resolve_team(self, text):
        """Match 'celtics', 'BOS', 'boston', or 'Boston Celtics' to a team name."""
        q = text.strip().lower()
        if not q:
            return None, []
        for name in self.team_ids:
            if q == name.lower() or q == self.team_abbr[name].lower():
                return name, []
        hits = [n for n in self.team_ids if q in n.lower()]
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
                roster = r.rename(columns={"PLAYER": "PLAYER_NAME"})[["PLAYER_ID", "PLAYER_NAME", "POSITION"]]
        except Exception as e:
            print("  Roster endpoint failed, using players who last played for this team:", e)
        if roster is None:
            pl = self.player_logs
            last = pl.sort_values("GAME_DATE").groupby("PLAYER_ID").tail(1)
            last = last[(last["TEAM_ID"] == team_id) & (last["SEASON"] == self.current_season)]
            roster = last.assign(POSITION="")[["PLAYER_ID", "PLAYER_NAME", "POSITION"]]
        self._roster_cache[team_id] = roster
        return roster

    def predict(self, home_team, away_team, game_date, exclude=()):
        home_id, away_id = self.team_ids[home_team], self.team_ids[away_team]
        excl = {e.lower() for e in exclude}
        rows = []
        for team_name, team_id, opp_id, is_home in [(home_team, home_id, away_id, 1),
                                                    (away_team, away_id, home_id, 0)]:
            for _, p in self.get_roster(team_id).iterrows():
                if p["PLAYER_NAME"].lower() in excl:
                    continue
                rows.append({"PLAYER_ID": p["PLAYER_ID"], "PLAYER_NAME": p["PLAYER_NAME"],
                             "POSITION": p["POSITION"], "TEAM_NAME": team_name, "TEAM_ID": team_id,
                             "OPP_TEAM_ID": opp_id, "HOME": is_home, "SEASON": self.current_season,
                             "GAME_DATE": game_date, "GAME_ID": "PRED"})
        future = pd.DataFrame(rows)

        pl = self.player_logs
        hist = pl[pl["PLAYER_ID"].isin(future["PLAYER_ID"]) & (pl["GAME_DATE"] < game_date)]
        last_game = hist.groupby("PLAYER_ID")["GAME_DATE"].max()
        feats = build_features(pd.concat([hist, future.drop(columns=["POSITION", "TEAM_NAME"])],
                                         ignore_index=True), self.team_ctx, self.ctx_cols)
        feats = feats[feats["GAME_ID"] == "PRED"].set_index("PLAYER_ID")

        out = future.set_index("PLAYER_ID")[["TEAM_NAME", "PLAYER_NAME", "POSITION"]].copy()
        out["GP"] = feats["GP_PRIOR"]
        out["LAST_GAME"] = last_game.reindex(out.index).dt.strftime("%Y-%m-%d")
        out["MIN_L10"] = feats["MIN_L10"]
        ok = out["GP"] >= MIN_PRIOR_GAMES
        for t in TARGETS:
            out[f"{t}_PRED"] = np.nan
            if ok.any():
                out.loc[ok, f"{t}_PRED"] = np.clip(
                    self.models[t].predict(feats.loc[out.index[ok], self.features]), 0, None)
            out[f"{t}_L10"] = feats[f"{t}_L10"]
        return out.reset_index(drop=True)


def print_team_table(preds, team, label):
    t = preds[preds["TEAM_NAME"] == team].sort_values("MIN_L10", ascending=False, na_position="last")
    table = pd.DataFrame({
        "Player": t["PLAYER_NAME"],
        "Pos": t["POSITION"].fillna(""),
        "GP": t["GP"].astype(int),
        "Last game": t["LAST_GAME"].fillna("-"),
        "MIN L10": t["MIN_L10"].round(1),
        "REB": t["REB_PRED"].round(1),
        "AST": t["AST_PRED"].round(1),
        "STL": t["STL_PRED"].round(1),
        "| REB L10": t["REB_L10"].round(1),
        "AST L10": t["AST_L10"].round(1),
        "STL L10": t["STL_L10"].round(1),
    })
    tot = t[[f"{x}_PRED" for x in TARGETS]].sum()
    width = 100
    print("\n" + "=" * width)
    print(f" {label}: {team}")
    print(f" Predicted team totals (all listed players): REB {tot.iloc[0]:.1f}   "
          f"AST {tot.iloc[1]:.1f}   STL {tot.iloc[2]:.1f}")
    print("=" * width)
    print(table.to_string(index=False, na_rep="-"))


# =====================================================================
# Interactive prompts
# =====================================================================
def ask_team(predictor, prompt):
    while True:
        text = input(prompt)
        if text.strip().lower() in {"q", "quit", "exit"}:
            return None
        if text.strip().lower() in {"list", "?"}:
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
            print("  Team not found. Type a name, city, or abbreviation (e.g. Celtics, Boston, BOS), "
                  "or 'list'.")


def ask_date():
    while True:
        text = input("Game date YYYY-MM-DD [Enter = today]: ").strip()
        if not text:
            return pd.Timestamp.today().normalize()
        try:
            return pd.Timestamp(text)
        except ValueError:
            print("  Invalid date, use YYYY-MM-DD.")


def main():
    parser = argparse.ArgumentParser(description="Predict NBA player rebounds, assists, and steals.")
    parser.add_argument("--refresh", action="store_true", help="re-download all data (ignore cache)")
    args = parser.parse_args()

    team_ctx, player_logs = load_data(args.refresh)
    current = team_ctx["SEASON"].iloc[-1]
    print(f"Current season: {current} | player-games: {len(player_logs):,} | "
          f"players: {player_logs['PLAYER_ID'].nunique()}")

    ctx_cols = [c for c in ALL_CTX_COLS if c in team_ctx.columns]
    features = feature_list(ctx_cols)
    print("Building features ...")
    feat_df = build_features(player_logs, team_ctx, ctx_cols)
    train_df = feat_df[feat_df["GP_PRIOR"] >= MIN_PRIOR_GAMES].dropna(subset=TARGETS)
    models = train_models(train_df, features)

    predictor = Predictor(team_ctx, player_logs, ctx_cols, features, models)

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
        exclude = [x.strip() for x in
                   input("Players to exclude, comma-separated (injured/out) [Enter = none]: ").split(",")
                   if x.strip()]

        print("\nPulling rosters and predicting ...")
        preds = predictor.predict(home, away, game_date, exclude)
        print_team_table(preds, home, "HOME")
        print_team_table(preds, away, "AWAY")
        print("\n'-' = fewer than", MIN_PRIOR_GAMES, "games of history. "
              "Check 'Last game' for players who may be injured or inactive.")

        again = input("\nPredict another matchup? [Y/n]: ").strip().lower()
        if again in {"n", "no", "q"}:
            break
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")
