import numpy as np
import pandas as pd
from pathlib import Path

out = Path("data")
out.mkdir(exist_ok=True)

np.random.seed(0)
n_users = 200
n_songs = 50
user_dim = 8
song_dim = 8

users = np.random.normal(size=(n_users, user_dim))
songs = np.random.normal(size=(n_songs, song_dim))

# true preference matrix (dot product) + bias
prefs = users @ songs.T

# Save
pd.DataFrame(users).to_csv(out / "users.csv", index=False)
pd.DataFrame(songs).to_csv(out / "songs.csv", index=False)
pd.DataFrame(prefs).to_csv(out / "preference_scores.csv", index=False)

print(f"Generated {n_users} users and {n_songs} songs in /data")
