"""
Streamlit website for the NBA prediction scripts.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

It reuses the logic in complex_rebounds.py, complex_assists.py and simple_assists_steals_rebounds.py.
The prompts from the terminal versions (home team, away team, game date, players OUT)
become form fields, and the printed tables become sortable tables on the page.

Data comes from the saved files in nba_cache/ by default, so the site works even on hosts
where stats.nba.com blocks requests (it often blocks cloud servers). Use the sidebar button
to try downloading fresh data.
"""

import contextlib
import glob
import io
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

import complex_assists as ca
import complex_rebounds as cr
import simple_assists_steals_rebounds as sp

st.set_page_config(page_title="NBA Player Prop Predictions", page_icon="🏀", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "nba_cache")
LIVE = {"on": False}   # whether calls to stats.nba.com are allowed right now


# =====================================================================
# Data access: use the saved nba_cache files first, download only when asked
# =====================================================================
def make_cached(mod):
    def cached(name, season, is_current, refresh, loader):
        os.makedirs(mod.CACHE_DIR, exist_ok=True)
        path = os.path.join(mod.CACHE_DIR, f"{name}_{season}.pkl")
        if os.path.exists(path) and not refresh:
            return pd.read_pickle(path)
        try:
            df = loader()
        except Exception:
            if os.path.exists(path):          # download failed: keep the saved copy
                return pd.read_pickle(path)
            raise
        if len(df):
            df.to_pickle(path)
        return df
    return cached


def make_fetch(mod):
    def fetch(endpoint_cls, retries=2, **kwargs):
        if not LIVE["on"]:
            raise RuntimeError("live downloads are turned off")
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                result = endpoint_cls(timeout=20, **kwargs)
                time.sleep(mod.REQUEST_SLEEP)
                return result
            except Exception as e:
                last_err = e
                time.sleep(2 * attempt)
        raise last_err
    return fetch


for _mod in (cr, sp):
    _mod.CACHE_DIR = CACHE_DIR
    _mod.cached = make_cached(_mod)
    _mod.fetch = make_fetch(_mod)


def data_version():
    """Changes whenever a cache file changes, so models retrain after a data refresh."""
    files = sorted(glob.glob(os.path.join(CACHE_DIR, "*.pkl")))
    return tuple((os.path.basename(f), os.path.getmtime(f)) for f in files)


# =====================================================================
# Model training (done once, then reused for every visitor)
# =====================================================================
@st.cache_resource(show_spinner=False)
def load_rebound_model(_version):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        pl, bio = cr.load_data(refresh=False)
        team_games = cr.make_team_games(pl)
        data = cr.build_dataset(pl, team_games, bio)
        features = cr.feature_list(data)
        train_df = data[(data["GP_PRIOR"] >= cr.MIN_PRIOR_GAMES) & data["REB"].notna()
                        & data[f"OPP_REB_ALLOWED_L{cr.TEAM_WINDOW}"].notna()]
        model, model_name = cr.train(train_df, features, show_importance=False)
        predictor = cr.Predictor(pl, bio, team_games, features, model)
    return predictor, model_name, log.getvalue(), pl["GAME_DATE"].max()


@st.cache_resource(show_spinner=False)
def load_props_model(_version):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        team_ctx, player_logs = sp.load_data(refresh=False)
        ctx_cols = [c for c in sp.ALL_CTX_COLS if c in team_ctx.columns]
        features = sp.feature_list(ctx_cols)
        feat_df = sp.build_features(player_logs, team_ctx, ctx_cols)
        train_df = feat_df[feat_df["GP_PRIOR"] >= sp.MIN_PRIOR_GAMES].dropna(subset=sp.TARGETS)
        models = sp.train_models(train_df, features)
        predictor = sp.Predictor(team_ctx, player_logs, ctx_cols, features, models)
    return predictor, log.getvalue(), player_logs["GAME_DATE"].max()


@st.cache_resource(show_spinner=False)
def load_assist_model(_version):
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        bundle = ca.build_model(refresh=False, show_importance=True)
    return bundle.predictor, bundle.model_name, log.getvalue(), bundle.last_date


def refresh_data():
    LIVE["on"] = True
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            cr.load_data(refresh=True)      # player logs + heights/positions
            sp.load_data(refresh=True)      # team season stats
    finally:
        LIVE["on"] = False
    st.cache_resource.clear()
    return log.getvalue()


# =====================================================================
# Helpers
# =====================================================================
def split_out(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def fmt_pct(x):
    return "-" if pd.isna(x) else f"{100 * x:.1f}%"


def pred_column(label, values):
    top = float(np.nanmax(values)) if len(values) and np.isfinite(np.nanmax(values)) else 1.0
    return st.column_config.ProgressColumn(label, min_value=0.0, max_value=max(top, 1.0), format="%.1f")


def show_rebound_team(data, team, label, game_date, excluded):
    W = cr.TEAM_WINDOW
    t = data[data["TEAM_NAME"] == team].sort_values(["REB_PRED", "MIN_L3"], ascending=False,
                                                    na_position="last")
    r = t.iloc[0]
    stale = (game_date - t["LAST_GAME"]).dt.days > cr.INACTIVE_DAYS
    note = np.where(t["LAST_GAME"].isna(), "no games", np.where(stale, "inactive?", ""))
    table = pd.DataFrame({
        "Player": t["PLAYER_NAME"].values,
        "Pos": t["POSITION"].fillna("").values,
        "Ht": t["HEIGHT"].fillna("").values,
        "GP": t["GP_PRIOR"].astype(int).values,
        "Last game": t["LAST_GAME"].dt.strftime("%Y-%m-%d").fillna("-").values,
        "MIN L3": t["MIN_L3"].round(1).values,
        "Predicted REB": t["REB_PRED"].round(1).values,
        "REB L3": t["REB_L3"].round(1).values,
        "REB L5": t["REB_L5"].round(1).values,
        "REB season": t["REB_SZN"].round(1).values,
        "REB%": [fmt_pct(x) for x in t["REB_PCT_L20"]],
        "Note": note,
    })

    st.subheader(f"{label}: {team}")
    c = st.columns(4)
    c[0].metric("Predicted team rebounds", f"{t['REB_PRED'].sum():.1f}")
    c[1].metric(f"Team REB (last {W})", f"{r[f'TM_REB_L{W}']:.1f}")
    c[2].metric(f"REB allowed (last {W})", f"{r[f'TM_REB_ALLOWED_L{W}']:.1f}")
    c[3].metric("Expected possessions", f"{r['EXP_POSS']:.1f}")
    st.caption(
        f"Last {W} games: FGA {r[f'TM_FGA_L{W}']:.1f} · FG% {fmt_pct(r[f'TM_FG_PCT_L{W}'])} · "
        f"OREB% {fmt_pct(r[f'TM_OREB_PCT_L{W}'])} · DREB% {fmt_pct(r[f'TM_DREB_PCT_L{W}'])} · "
        f"Tonight: own misses {r['EXP_OREB_CHANCES']:.1f}, opponent misses {r['EXP_DREB_CHANCES']:.1f}")
    out = [n for tm, n in excluded if tm == team]
    if out:
        st.caption(f"OUT: {', '.join(out)} · regulars' missing rebounds: {r['MISSING_REB']:.1f} per game")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Predicted REB": pred_column("Predicted REB", table["Predicted REB"])})


def show_assist_team(data, team, label, game_date, excluded):
    W, S = ca.TEAM_WINDOW, ca.SHORT_WINDOW
    t = data[data["TEAM_NAME"] == team].sort_values(["AST_PRED", "MIN_L3"], ascending=False,
                                                    na_position="last")
    r = t.iloc[0]
    stale = (game_date - t["LAST_GAME"]).dt.days > ca.INACTIVE_DAYS
    note = np.where(t["LAST_GAME"].isna(), "no games", np.where(stale, "inactive?", ""))
    table = pd.DataFrame({
        "Player": t["PLAYER_NAME"].values,
        "Pos": t["POSITION"].fillna("").values,
        "GP": t["GP_PRIOR"].astype(int).values,
        "Last game": t["LAST_GAME"].dt.strftime("%Y-%m-%d").fillna("-").values,
        "MIN L3": t["MIN_L3"].round(1).values,
        "Predicted AST": t["AST_PRED"].round(1).values,
        "AST L3": t["AST_L3"].round(1).values,
        "AST L5": t["AST_L5"].round(1).values,
        "AST season": t["AST_SZN"].round(1).values,
        "AST%": [fmt_pct(x) for x in t["AST_PCT_L20"]],
        "USG%": [fmt_pct(x) for x in t["USG_L20"]],
        "Team AST share": [fmt_pct(x) for x in t["AST_SHARE_L10"]],
        "Opp AST allowed to pos": t[f"OPP_AST_ALLOWED_POS_L{W}"].round(1).values,
        "Note": note,
    })
    lg = r["TM_LG_AST"]
    vs = r[f"OPP_AST_ALLOWED_L{W}"] - lg if pd.notna(lg) else np.nan

    st.subheader(f"{label}: {team}")
    c = st.columns(4)
    c[0].metric(f"Opponent AST allowed (last {W})", f"{r[f'OPP_AST_ALLOWED_L{W}']:.1f}",
                delta=None if pd.isna(vs) else f"{vs:+.1f} vs league avg", delta_color="off")
    c[1].metric("Predicted team assists", f"{t['AST_PRED'].sum():.1f}")
    c[2].metric(f"Team AST (last {W})", f"{r[f'TM_AST_L{W}']:.1f}")
    c[3].metric("Expected possessions", f"{r['EXP_POSS']:.1f}")
    st.caption(
        f"Opponent allows: {r[f'OPP_AST_ALLOWED_L{S}']:.1f} AST last {S} · "
        f"{r[f'OPP_AST_ALLOWED_PER100_L{W}']:.1f} per 100 poss · "
        f"{fmt_pct(r[f'OPP_AST_RATE_ALLOWED_L{W}'])} of makes assisted · "
        f"to G {r[f'OPP_AST_ALLOWED_G_L{W}']:.1f} / F {r[f'OPP_AST_ALLOWED_F_L{W}']:.1f} / "
        f"C {r[f'OPP_AST_ALLOWED_C_L{W}']:.1f} · "
        f"Tonight's expected team AST (pace-adjusted): {r['EXP_TEAM_AST_PACE']:.1f}")
    rest = []
    if r["TM_B2B"] == 1:
        rest.append(f"{team} on a back-to-back")
    if r["OPP_B2B"] == 1:
        rest.append("opponent on a back-to-back")
    out = [n for tm, n in excluded if tm == team]
    if out:
        st.caption(f"OUT: {', '.join(out)} · missing assists {r['MISSING_AST']:.1f} per game "
                   f"({fmt_pct(r['MISSING_AST_SHARE'])} of the rotation's assists, redistributed to teammates)")
    if r["OPP_MISSING_MIN"] > 0:
        rest.append(f"opponent missing {r['OPP_MISSING_MIN']:.0f} regular minutes")
    if rest:
        st.caption(" · ".join(rest))
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Predicted AST": pred_column("Predicted AST", table["Predicted AST"])})


def show_props_team(preds, team, label):
    t = preds[preds["TEAM_NAME"] == team].sort_values("MIN_L10", ascending=False, na_position="last")
    table = pd.DataFrame({
        "Player": t["PLAYER_NAME"].values,
        "Pos": t["POSITION"].fillna("").values,
        "GP": t["GP"].astype(int).values,
        "Last game": t["LAST_GAME"].fillna("-").values,
        "MIN L10": t["MIN_L10"].round(1).values,
        "REB": t["REB_PRED"].round(1).values,
        "AST": t["AST_PRED"].round(1).values,
        "STL": t["STL_PRED"].round(1).values,
        "REB L10": t["REB_L10"].round(1).values,
        "AST L10": t["AST_L10"].round(1).values,
        "STL L10": t["STL_L10"].round(1).values,
    })
    st.subheader(f"{label}: {team}")
    c = st.columns(3)
    c[0].metric("Predicted team REB", f"{t['REB_PRED'].sum():.1f}")
    c[1].metric("Predicted team AST", f"{t['AST_PRED'].sum():.1f}")
    c[2].metric("Predicted team STL", f"{t['STL_PRED'].sum():.1f}")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "REB": pred_column("REB", table["REB"]),
        "AST": pred_column("AST", table["AST"]),
        "STL": pred_column("STL", table["STL"]),
    })


def resolve_out_names(predictor, teams, terms):
    """Partial, accent-insensitive name matching (same rule as complex_rebounds.py)."""
    norm = [cr.norm_name(x) for x in terms if cr.norm_name(x)]
    matched = []
    for team in teams:
        for name in predictor.get_roster(predictor.team_ids[team])["PLAYER_NAME"]:
            if any(x in cr.norm_name(name) for x in norm):
                matched.append((team, name))
    unmatched = [x for x in norm if not any(x in cr.norm_name(n) for _, n in matched)]
    return matched, unmatched


# =====================================================================
# Page
# =====================================================================
st.title("🏀 NBA Player Prop Predictions")

with st.sidebar:
    st.header("Settings")
    model_choice = st.radio(
        "Prediction model",
        ["Rebounds (detailed model)", "Assists (detailed model)", "Rebounds, assists & steals"],
        help="Rebounds = complex_rebounds.py. Assists = complex_assists.py. "
             "The last = simple_assists_steals_rebounds.py.")
    live_rosters = st.toggle(
        "Fetch live rosters from stats.nba.com", value=False,
        help="Off: rosters come from who played for each team most recently in the saved data. "
             "Turn on to pull official rosters (slower, and may fail on cloud hosts).")
    st.divider()
    if st.button("Refresh data from stats.nba.com"):
        with st.spinner("Downloading the latest box scores..."):
            st.session_state["refresh_log"] = refresh_data()
        st.success("Done. Models will retrain on the next prediction.")
    if st.session_state.get("refresh_log"):
        with st.expander("Refresh log"):
            st.code(st.session_state["refresh_log"] or "(no output)")

version = data_version()
detailed = model_choice.startswith("Rebounds (detailed")
assists = model_choice.startswith("Assists")
with st.spinner("Training the model on 2025-26 and 2026-27 games (first load takes a minute or two)..."):
    if detailed:
        predictor, model_name, train_log, last_date = load_rebound_model(version)
    elif assists:
        predictor, model_name, train_log, last_date = load_assist_model(version)
    else:
        predictor, train_log, last_date = load_props_model(version)
        model_name = "best of Ridge / Poisson GLM / gradient boosting per stat"

st.caption(f"Data through {last_date:%B %d, %Y} · Model: {model_name}")

teams = sorted(predictor.team_ids)
with st.form("matchup"):
    c1, c2, c3 = st.columns([2, 2, 1])
    home = c1.selectbox("Home team", teams, index=0)
    away = c2.selectbox("Away team", teams, index=1)
    game_date = c3.date_input("Game date", value=pd.Timestamp.today().date())
    out_text = st.text_input("Players OUT tonight (comma-separated, last names OK)",
                             placeholder="e.g. tatum, porzingis, embiid")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    if home == away:
        st.error("Pick two different teams.")
        st.stop()
    game_ts = pd.Timestamp(game_date).normalize()
    LIVE["on"] = live_rosters
    if live_rosters:
        predictor._roster_cache.clear()
    try:
        with st.spinner("Pulling rosters and predicting..."), contextlib.redirect_stdout(io.StringIO()):
            if detailed or assists:
                data_pred, excluded, unmatched = predictor.predict(home, away, game_ts, split_out(out_text))
            else:
                excluded, unmatched = resolve_out_names(predictor, [home, away], split_out(out_text))
                preds = predictor.predict(home, away, game_ts, [n for _, n in excluded])
    finally:
        LIVE["on"] = False

    if excluded:
        st.info("Marked OUT: " + ", ".join(f"{n} ({t})" for t, n in excluded))
    if unmatched:
        st.warning("Not found on either roster (ignored): " + ", ".join(unmatched))

    home_tab, away_tab = st.tabs([f"🏠 {home}", f"✈️ {away}"])
    if detailed:
        with home_tab:
            show_rebound_team(data_pred, home, "HOME", game_ts, excluded)
        with away_tab:
            show_rebound_team(data_pred, away, "AWAY", game_ts, excluded)
    elif assists:
        with home_tab:
            show_assist_team(data_pred, home, "HOME", game_ts, excluded)
        with away_tab:
            show_assist_team(data_pred, away, "AWAY", game_ts, excluded)
    else:
        with home_tab:
            show_props_team(preds, home, "HOME")
        with away_tab:
            show_props_team(preds, away, "AWAY")

    with st.expander("Column guide"):
        st.markdown(f"""
- **Predicted** columns are the model's expected value for this game: 7.4 means "around 7". Compare with a prop line.
- **GP**: games of history the model has for the player. Players with fewer than {cr.MIN_PRIOR_GAMES} games get no prediction.
- **Last game**: the player's most recent game. *inactive?* means it was more than {cr.INACTIVE_DAYS} days ago;
  the player may be hurt, so add them to Players OUT and predict again.
- **MIN L3**: average minutes over the last 3 games (MIN L10 in the rebounds, assists & steals model). **L3 / L5 / season**: actual averages, for comparison.
- **REB%**: share of available rebounds the player grabs while on the floor (last 20 games).
- **REB allowed**: rebounds the team gives up per game. A high number on the opponent boosts your players.
- In the detailed models, players marked OUT are counted as missing teammates, so their rebounds / assists
  are redistributed.
""")
        if assists:
            st.markdown(f"""
**Assists model**
- **Opponent AST allowed** is the main matchup input: assists the opponent gives up per game over its last
  {ca.TEAM_WINDOW} games (also last {ca.SHORT_WINDOW}, per 100 possessions, share of makes assisted, and by position).
- **Opp AST allowed to pos**: assists the opponent allows per game to the player's position group.
- **AST%**: share of teammates' made shots the player assisted while on the floor (last 20 games).
- **USG%**: share of team possessions the player uses while on the floor. **Team AST share**: share of team assists (last 10).
- **Missing assists**: season assists of regulars marked OUT (or not playing); the model hands their share to
  the remaining players, weighted by each player's playmaking role. Missing players on the opponent help too.
- Pace, rest days and back-to-backs for both teams, and home/away are also model inputs.
""")

with st.expander("Model details"):
    st.code(train_log or "(no output)")
