from src.env import SongRecEnv
from src.agent import Agent, DQN
import torch
import numpy as np

def main():
    env = SongRecEnv()
    state_dim = env.user_dim
    n_actions = env.n_songs
    agent = Agent(state_dim, n_actions)
    try:
        agent.model.load_state_dict(torch.load('models/dqn_songrec.pt', map_location=agent.device))
    except Exception as e:
        print('No trained model found. Run train.py first.')
        return
    N = 500
    rewards = []
    for _ in range(N):
        state = env.reset()
        action = agent.select_action(state, epsilon=0.0)
        _, reward, _, info = env.step(action)
        rewards.append(reward)
    print(f'Average reward over {N} trials: {np.mean(rewards):.4f}')

if __name__ == '__main__':
    main()
