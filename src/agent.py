import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class DQN(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )
    def forward(self, x):
        return self.net(x)

class Agent:
    def __init__(self, state_dim, n_actions, lr=1e-3, gamma=0.99, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_actions = n_actions
        self.model = DQN(state_dim, n_actions).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.gamma = gamma

    def select_action(self, state, epsilon=0.1):
        # epsilon-greedy
        if np.random.rand() < epsilon:
            return np.random.randint(0, self.n_actions)
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.model(state_t).cpu().numpy()[0]
        return int(q.argmax())

    def update(self, state, action, reward, next_state=None):
        # single-step update for contextual bandit (target is reward)
        self.model.train()
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_vals = self.model(state_t)
        target = q_vals.clone().detach()
        target_val = torch.tensor([[reward]], dtype=torch.float32, device=self.device)
        target[0, action] = target_val
        loss = self.loss_fn(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu().item())
