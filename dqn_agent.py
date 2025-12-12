
# Simple, clear DQN agent for Connect4
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

# Simple epsilon decay
class EpsilonScheduler:
    def __init__(self, start=1.0, end=0.01, decay=0.995):
        self.start = start
        self.end = end
        self.decay = decay
    def get(self, step):
        return max(self.end, self.start * (self.decay ** step))

# Simple Q-network (Conv + FC)
class QNetwork(nn.Module):
    def __init__(self, input_shape, num_actions, hidden_dim=128):
        super().__init__()
        nrows, ncols = input_shape
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * nrows * ncols, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_actions)
        )
    def forward(self, x):
        # x: (batch, nrows, ncols) or (nrows, ncols)
        if x.ndim == 2:
            x = x[None, None, ...].float()
        elif x.ndim == 3:
            x = x[:, None, ...].float()
        else:
            x = x.float()
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# Simple experience replay
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    def add(self, s, a, r, ns, d):
        self.buffer.append((s, a, r, ns, d))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        s, a, r, ns, d = zip(*batch)
        return (np.array(s), np.array(a), np.array(r), np.array(ns), np.array(d))
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, board_shape, num_actions, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 hidden_dim=128, buffer_size=10000, target_update=1000, device='cpu'):
        self.device = torch.device(device)
        self.num_actions = num_actions
        self.gamma = gamma
        self.target_update = target_update
        self.q = QNetwork(board_shape, num_actions, hidden_dim).to(self.device)
        self.target = QNetwork(board_shape, num_actions, hidden_dim).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer = ReplayBuffer(buffer_size)
        self.epsilon_sched = EpsilonScheduler(epsilon_start, epsilon_end, epsilon_decay)
        self.epsilon = epsilon_start
        # `step` is used for training steps (targets, gradient updates).
        # `action_step` tracks the number of action selections for epsilon decay so
        # that epsilon decays with play rather than only on training steps.
        self.step = 0
        self.action_step = 0

    def select_action(self, state, valid_actions=None):
        if valid_actions is None:
            valid_actions = list(range(self.num_actions))
        eps = self.epsilon_sched.get(self.action_step)
        if random.random() < eps:
            action = random.choice(valid_actions)
            self.action_step += 1
            return action
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
            qvals = self.q(state_tensor)
            qvals = qvals.cpu().numpy().flatten()
            # Mask invalid actions
            mask = np.full_like(qvals, -np.inf)
            for a in valid_actions:
                mask[a] = qvals[a]
            action = int(np.argmax(mask))
        self.action_step += 1
        return action

    def store_transition(self, s, a, r, ns, d):
        self.buffer.add(s, a, r, ns, d)

    def train(self, batch_size=32):
        if len(self.buffer) < batch_size:
            return None
        s, a, r, ns, d = self.buffer.sample(batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.long, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)
        qvals = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(ns).max(1)[0]
            target = r + self.gamma * next_q * (1 - d)
        loss = self.loss_fn(qvals, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        self.step += 1
        if self.step % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        # Epsilon should reflect action selections; update from action_step
        self.epsilon = self.epsilon_sched.get(self.action_step)
        return loss.item()

    def save(self, path):
        torch.save({
            'q': self.q.state_dict(),
            'target': self.target.state_dict(),
            'opt': self.opt.state_dict(),
            'step': self.step,
            'epsilon': self.epsilon
        }, path)

    def load(self, path):
        d = torch.load(path, map_location=self.device)
        self.q.load_state_dict(d['q'])
        self.target.load_state_dict(d['target'])
        self.opt.load_state_dict(d['opt'])
        self.step = d.get('step', 0)
        self.epsilon = d.get('epsilon', 1.0)
