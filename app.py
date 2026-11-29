
import streamlit as st
import requests
import pandas as pd
import math
from datetime import date, timedelta

st.set_page_config(
    page_title="Football AI Predictor",
    page_icon="⚽",
    layout="wide"
)

API_URL = "https://api.football-data.org/v4"

st.title("⚽ Football AI Predictor")
st.caption("Match analysis | 1X2 predictions")

st.sidebar.header("Prediction Settings")
history_days = st.sidebar.slider(
    "Historical matches (days)", 60, 365, 180
)
max_goals = 7

def get_headers():
    token = st.secrets.get("FOOTBALL_API_TOKEN", "")
    return {"X-Auth-Token": token}

@st.cache_data(ttl=1800)
def get_competitions(token):
    response = requests.get(
        f"{API_URL}/competitions",
        headers={"X-Auth-Token": token},
        timeout=20
    )
    response.raise_for_status()
    return response.json().get("competitions", [])

@st.cache_data(ttl=1800)
def get_matches(code, start, end, token):
    response = requests.get(
        f"{API_URL}/competitions/{code}/matches",
        headers={"X-Auth-Token": token},
        params={"dateFrom": start, "dateTo": end},
        timeout=30
    )
    response.raise_for_status()
    return response.json().get("matches", [])

def poisson(lam, k):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def predict(home, away, matches):
    finished = [
        m for m in matches
        if m.get("status") == "FINISHED"
        and m.get("score", {}).get("fullTime", {}).get("home") is not None
        and m.get("score", {}).get("fullTime", {}).get("away") is not None
    ]

    if len(finished) < 10:
        return None

    stats = {}

    for m in finished:
        h = m["homeTeam"]["name"]
        a = m["awayTeam"]["name"]
        hg = m["score"]["fullTime"]["home"]
        ag = m["score"]["fullTime"]["away"]

        for team in (h, a):
            if team not in stats:
                stats[team] = {
                    "home_scored": [],
                    "home_conceded": [],
                    "away_scored": [],
                    "away_conceded": []
                }

        stats[h]["home_scored"].append(hg)
        stats[h]["home_conceded"].append(ag)
        stats[a]["away_scored"].append(ag)
        stats[a]["away_conceded"].append(hg)

    if home not in stats or away not in stats:
        return None

    def avg(values, default):
        return sum(values) / len(values) if values else default

    all_home = [m["score"]["fullTime"]["home"] for m in finished]
    all_away = [m["score"]["fullTime"]["away"] for m in finished]

    league_home = avg(all_home, 1.35)
    league_away = avg(all_away, 1.10)

    hs = stats[home]
    aws = stats[away]

    home_attack = avg(hs["home_scored"], league_home) / league_home
    home_defence = avg(hs["home_conceded"], league_away) / league_away
    away_attack = avg(aws["away_scored"], league_away) / league_away
    away_defence = avg(aws["away_conceded"], league_home) / league_home

    expected_home = league_home * home_attack * away_defence
    expected_away = league_away * away_attack * home_defence

    expected_home = max(0.15, min(expected_home, 4.5))
    expected_away = max(0.15, min(expected_away, 4.5))

    p_home = [poisson(expected_home, i) for i in range(max_goals)]
    p_away = [poisson(expected_away, i) for i in range(max_goals)]

    home_win = draw = away_win = 0

    for h in range(max_goals):
        for a in range(max_goals):
            probability = p_home[h] * p_away[a]
            if h > a:
                home_win += probability
            elif h == a:
                draw += probability
            else:
                away_win += probability

    total = home_win + draw + away_win

    return {
        "Home win": home_win / total * 100,
        "Draw": draw / total * 100,
        "Away win": away_win / total * 100,
        "Expected home goals": expected_home,
        "Expected away goals": expected_away
    }

try:
    token = st.secrets["FOOTBALL_API_TOKEN"]
except Exception:
    st.warning("API token not configured yet. Complete Step 4.")
    st.stop()

try:
    competitions = get_competitions(token)

    if not competitions:
        st.error("No competitions available for this API account.")
        st.stop()

    choices = {
        f"{c['name']} ({c['code']})": c["code"]
        for c in competitions
        if c.get("code")
    }

    selected = st.selectbox(
        "Choose football competition",
        list(choices.keys())
    )

    code = choices[selected]

    today = date.today()
    start = today - timedelta(days=history_days)
    end = today + timedelta(days=30)

    with st.spinner("Loading football data..."):
        matches = get_matches(
            code,
            start.isoformat(),
            end.isoformat(),
            token
        )

    upcoming = [
        m for m in matches
        if m.get("status") in ("SCHEDULED", "TIMED")
    ]

    st.subheader("📅 Upcoming Matches")
    st.caption(f"{len(upcoming)} fixtures found in the selected date range.")

    predictions = []

    for match in upcoming:
        home = match["homeTeam"]["name"]
        away = match["awayTeam"]["name"]

        result = predict(home, away, matches)

        if result is None:
            continue

        predictions.append({
            "Date": match["utcDate"][:10],
            "Home": home,
            "Away": away,
            "1 (%)": round(result["Home win"], 1),
            "X (%)": round(result["Draw"], 1),
            "2 (%)": round(result["Away win"], 1),
            "Expected goals": (
                f"{result['Expected home goals']:.1f} - "
                f"{result['Expected away goals']:.1f}"
            )
        })

    if predictions:
        df = pd.DataFrame(predictions)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("📊 Prediction Details")

        selected_match = st.selectbox(
            "Select a match",
            [f"{p['Home']} vs {p['Away']}" for p in predictions]
        )

        p = next(
            x for x in predictions
            if f"{x['Home']} vs {x['Away']}" == selected_match
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Home win (1)", f"{p['1 (%)']}%")
        c2.metric("Draw (X)", f"{p['X (%)']}%")
        c3.metric("Away win (2)", f"{p['2 (%)']}%")

        st.info(
            "These are statistical estimates, not guaranteed outcomes. "
            "They use available finished matches in the selected competition."
        )
    else:
        st.info(
            "No predictions available. There may be no upcoming fixtures "
            "or insufficient historical data for the teams."
        )

    st.caption("Data: football-data.org | Model: Poisson goals model")

except requests.HTTPError as e:
    st.error(f"Football API error: {e}")
except requests.RequestException as e:
    st.error(f"Connection error: {e}")
except Exception as e:
    st.error(f"Something went wrong: {e}")
