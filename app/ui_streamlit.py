import streamlit as st
import pandas as pd
import numpy as np
import torch
from src.agent import Agent

st.set_page_config(page_title='RL Song Recommender', layout='centered')
st.title('RL-based Song Recommendation (Demo)')

# Load data
users = pd.read_csv('data/users.csv')
songs = pd.read_csv('data/songs.csv')
prefs = pd.read_csv('data/preference_scores.csv')

st.sidebar.header('User / Environment')
user_idx = st.sidebar.number_input('User index', min_value=0, max_value=len(users)-1, value=0)
epsilon = st.sidebar.slider('Epsilon (randomness)', 0.0, 1.0, 0.1)

# load agent
state_dim = users.shape[1]
n_actions = songs.shape[0]
agent = Agent(state_dim, n_actions)
try:
    agent.model.load_state_dict(torch.load('models/dqn_songrec.pt', map_location=agent.device))
    st.sidebar.success('Loaded trained model.')
except:
    st.sidebar.warning('No trained model found. Run train.py first.')

if st.button('Recommend'):
    state = users.iloc[user_idx].values.astype('float32')
    action = agent.select_action(state, epsilon=epsilon)
    # compute true preference
    pref = float(prefs.values[user_idx, action])
    st.write(f'**Recommended song index:** {action}')
    st.write(f'**Estimated preference score (true):** {pref:.3f}')
    st.write('You can press Recommend repeatedly to sample with epsilon randomness.')

st.header('Top songs for chosen user (ground-truth ranking)')
# show top 8 songs by pref
topk = np.argsort(-prefs.values[user_idx])[:8]
df = pd.DataFrame({
    'song_idx': topk,
    'score': prefs.values[user_idx, topk]
})
st.table(df)
