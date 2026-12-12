# NBA Player Prop Predictions

A Streamlit website for two models:

- **Rebounds (detailed model)**: `complex_rebounds.py`
- **Rebounds, assists & steals**: `simple_assists_steals_rebounds.py`

Pick a home team, an away team, a game date and any players who are OUT (comma-separated, last names OK),
then click **Predict**.

## Run on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

The first prediction trains the model (about 30 seconds); after that it is instant.

## Data

The app reads the saved box scores in `nba_cache/`, so commit that folder to GitHub.
stats.nba.com often blocks cloud servers, so on Streamlit Cloud the **Refresh data** button may fail.
To update the site, run `python complex_rebounds.py --refresh` on your computer (or click Refresh data
in the local app), then commit and push the new `nba_cache/*.pkl` files.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, choose the repo, branch `main`, main file `app.py`, then **Deploy**.
