from src.env import SongRecEnv
from src.agent import Agent
import numpy as np
import torch
import os

def main():
    os.makedirs('models', exist_ok=True)
    env = SongRecEnv()
    state_dim = env.user_dim
    n_actions = env.n_songs
    agent = Agent(state_dim, n_actions, lr=1e-3)

    n_epochs = 2000
    epsilon_start = 0.5
    epsilon_end = 0.05

    for ep in range(n_epochs):
        state = env.reset()
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * (1 - ep / n_epochs)
        action = agent.select_action(state, epsilon=epsilon)
        _, reward, done, info = env.step(action)
        loss = agent.update(state, action, reward)

        if (ep+1) % 200 == 0:
            print(f"Epoch {ep+1}/{n_epochs}  epsilon={epsilon:.3f}  reward={reward:.3f}  loss={loss:.4f} pref={info['pref']:.3f}")

    # save model
    torch.save(agent.model.state_dict(), 'models/dqn_songrec.pt')
    print('Training complete. Model saved to models/dqn_songrec.pt')

if __name__ == '__main__':
    main()
