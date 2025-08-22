import numpy as np
import pandas as pd

class SongRecEnv:
    """
    Simple environment:
    - state: user embedding (vector)
    - action: index of chosen song (0..n_songs-1)
    - reward: sigmoid of true preference score (higher is better) with noise
    """
    def __init__(self, users_path="data/users.csv", songs_path="data/songs.csv", prefs_path="data/preference_scores.csv"):
        self.users = pd.read_csv(users_path).values
        self.songs = pd.read_csv(songs_path).values
        self.prefs = pd.read_csv(prefs_path).values
        self.n_users = len(self.users)
        self.n_songs = len(self.songs)
        self.user_dim = self.users.shape[1]
        self.song_dim = self.songs.shape[1]
        self.reset()

    def reset(self):
        # sample a random user
        self.user_idx = np.random.randint(0, self.n_users)
        return self._get_state()

    def _get_state(self):
        return self.users[self.user_idx].astype('float32')

    def step(self, action):
        # action: song index
        pref = self.prefs[self.user_idx, action]
        # convert to reward in [0,1]
        reward = 1.0 / (1.0 + np.exp(-0.5 * (pref)))  # sigmoid-ish
        # add small gaussian noise
        reward = float(reward + np.random.normal(scale=0.05))
        done = True  # one-step episode (contextual bandit style)
        info = {"pref": float(pref)}
        next_state = None
        return next_state, reward, done, info
