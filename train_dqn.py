"""
Multi-Agent DQN Training with TensorBoard and Checkpointing.

This script trains two independent DQN agents in Connect-Four using:
- Freeze-block alternating training to reduce nonstationarity
- Target network stabilization
- Large replay buffers for experience averaging
- TensorBoard logging for real-time monitoring
- Checkpointing to save the best models
- Convergence tracking via moving-average win rates

Key design for multi-agent DQN stability:
1. Each agent has independent Q-network, target network, and replay buffer
2. Only the acting agent stores its transition and trains each step
3. Freeze-block: alternate which agent trains in blocks of episodes
4. Target networks updated infrequently (every 2000 steps) for stability
5. Large buffers (100k transitions) to average over many policies
"""

import numpy as np
import torch
import sys
import time
from pathlib import Path
from typing import Tuple, List, Dict
from collections import deque

# Add environment directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'environment'))

from dqn_agent import DQNAgent
from env import ConnectFour


try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")


def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


class MultiAgentTrainerWithCheckpoints:
    """
    Multi-agent DQN trainer with TensorBoard logging and checkpointing.
    
    Mitigates nonstationarity through:
    - Independent replay buffers per agent
    - Freeze-block alternating training focus
    - Slow target network updates
    - Large experience buffers
    """

    def __init__(self,
                 env: ConnectFour,
                 agent1: DQNAgent,
                 agent2: DQNAgent,
                 num_episodes: int = 5000,
                 batch_size: int = 32,
                 log_dir: str = './runs'):
        self.env = env
        self.agents = [agent1, agent2]
        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.log_dir = Path(log_dir)
        
        # Create logs directory
        self.log_dir.mkdir(exist_ok=True)
        
        # TensorBoard
        self.writer = None
        if HAS_TENSORBOARD:
            timestamp = int(time.time())
            self.writer = SummaryWriter(log_dir=str(self.log_dir / f'run_{timestamp}'))
        
        # Statistics
        self.wins = [0, 0]
        self.draws = 0
        self.episode_rewards = deque(maxlen=100)
        self.episode_losses = [[], []]  # Per-agent
        self.episode_winners = deque(maxlen=100)
        
        # Best models tracking
        self.best_win_rate = [0.0, 0.0]
        self.moving_avg_window = 100

    @staticmethod
    def valid_actions_from_state(state: np.ndarray) -> List[int]:
        """Get valid column indices (not full)."""
        nrows = state.shape[0]
        valid = [c for c in range(state.shape[1]) if np.sum(state[:, c] > 0) < nrows]
        return valid

    def play_episode(self, training: bool = True, train_focus: int = None) -> Tuple[int, float, float]:
        """
        Play a single episode.
        
        Args:
            training: Whether to perform learning
            train_focus: 0 or 1 to train only that agent; None to train acting agent
            
        Returns:
            winner (0=draw, 1=agent1, 2=agent2), rewards for both agents
        """
        state = self.env.reset()
        done = False
        player_turn = 0
        totals = [0.0, 0.0]
        max_steps = state.shape[0] * state.shape[1]
        steps = 0
        
        while not done and steps < max_steps:
            current_agent = self.agents[player_turn]
            current_player_id = player_turn + 1
            
            valid_actions = self.valid_actions_from_state(state)
            if len(valid_actions) == 0:
                break
            
            action = current_agent.select_action(state, valid_actions)
            next_state, rewards, done = self.env.step(action, player=current_player_id)
            reward_agent1, reward_agent2 = rewards
            
            # Store only acting agent's transition
            if player_turn == 0:
                current_agent.store_transition(state, action, reward_agent1, next_state, done)
            else:
                current_agent.store_transition(state, action, reward_agent2, next_state, done)
            
            # Train acting agent or focus agent
            if training:
                if train_focus is None or train_focus == player_turn:
                    loss = current_agent.train(self.batch_size)
                    if loss is not None:
                        self.episode_losses[player_turn].append(loss)
            
            totals[0] += reward_agent1
            totals[1] += reward_agent2
            
            state = next_state
            player_turn = 1 - player_turn
            steps += 1
        
        # Determine winner
        winner = 0
        if totals[0] > totals[1]:
            winner = 1
            self.wins[0] += 1
        elif totals[1] > totals[0]:
            winner = 2
            self.wins[1] += 1
        else:
            self.draws += 1
        
        self.episode_rewards.append(tuple(totals))
        self.episode_winners.append(winner)
        return winner, totals[0], totals[1]

    def _get_moving_avg_win_rate(self, agent_idx: int) -> float:
        """Calculate moving average win rate for an agent based on recent winners."""
        if len(self.episode_winners) == 0:
            return 0.0
        wins = sum(1 for w in self.episode_winners if (w == 1 and agent_idx == 0) or (w == 2 and agent_idx == 1))
        return wins / len(self.episode_winners)

    def save_checkpoint(self, episode: int):
        """Save agent models to agent1_model.pt and agent2_model.pt."""
        self.agents[0].save('agent1_model.pt')
        self.agents[1].save('agent2_model.pt')

    def train(self, freeze_block: int = 1000, print_every: int = 100, 
              checkpoint_every: int = 500):
        """
        Main training loop with multi-agent stabilization.
        
        Args:
            freeze_block: Episodes per agent-training block (nonstationarity mitigation)
            print_every: Progress printing frequency
            checkpoint_every: Checkpointing frequency
        """
        start_time = time.time()
        
        print(f"Training for {self.num_episodes} episodes on device {get_device()}")
        print(f"Freeze-block: {freeze_block} (nonstationarity mitigation)")
        print(f"TensorBoard: {'Enabled' if HAS_TENSORBOARD else 'Disabled'}\n")
        
        for episode in range(self.num_episodes):
            # Freeze-block: alternate training focus every freeze_block episodes
            block = (episode // freeze_block) % 2
            train_focus = block
            
            winner, r1, r2 = self.play_episode(training=True, train_focus=train_focus)
            
            # Logging and metrics
            if (episode + 1) % print_every == 0 or episode == 0:
                elapsed = time.time() - start_time
                total_games = episode + 1
                
                # Recent statistics
                recent_rewards = list(self.episode_rewards)[-print_every:]
                avg_r1 = np.mean([r[0] for r in recent_rewards]) if recent_rewards else 0
                avg_r2 = np.mean([r[1] for r in recent_rewards]) if recent_rewards else 0
                
                # Win rates
                win_rate1 = self.wins[0] / total_games
                win_rate2 = self.wins[1] / total_games
                draw_rate = self.draws / total_games
                
                print(f"\n{'='*70}")
                print(f"Episode {episode+1}/{self.num_episodes} | Elapsed: {elapsed:.1f}s")
                print(f"{'='*70}")
                print(f"Rewards (last {print_every}): Agent1={avg_r1:+.3f}, Agent2={avg_r2:+.3f}")
                print(f"Win Rates:  Agent1={win_rate1:.3f} ({self.wins[0]} wins), "
                      f"Agent2={win_rate2:.3f} ({self.wins[1]} wins), "
                      f"Draw={draw_rate:.3f} ({self.draws} draws)")
                print(f"Epsilons:   Agent1={self.agents[0].epsilon:.4f}, Agent2={self.agents[1].epsilon:.4f}")
                print(f"Focus:      Training Agent {train_focus + 1}")
                
                # TensorBoard logging
                if self.writer:
                    self.writer.add_scalar('train/agent1_avg_reward', avg_r1, episode)
                    self.writer.add_scalar('train/agent2_avg_reward', avg_r2, episode)
                    self.writer.add_scalar('train/agent1_win_rate', win_rate1, episode)
                    self.writer.add_scalar('train/agent2_win_rate', win_rate2, episode)
                    self.writer.add_scalar('train/draw_rate', draw_rate, episode)
                    self.writer.add_scalar('train/agent1_epsilon', self.agents[0].epsilon, episode)
                    self.writer.add_scalar('train/agent2_epsilon', self.agents[1].epsilon, episode)
                    
                    # Loss logging
                    if self.episode_losses[0]:
                        avg_loss1 = np.mean(self.episode_losses[0][-100:])
                        self.writer.add_scalar('train/agent1_avg_loss', avg_loss1, episode)
                    if self.episode_losses[1]:
                        avg_loss2 = np.mean(self.episode_losses[1][-100:])
                        self.writer.add_scalar('train/agent2_avg_loss', avg_loss2, episode)
                    
                    self.writer.flush()
            
            # Checkpointing
            if (episode + 1) % checkpoint_every == 0:
                self.save_checkpoint(episode + 1)
                print(f"\n✓ Checkpoint saved at episode {episode + 1}")
        
        # Final checkpoint
        self.save_checkpoint(self.num_episodes)
        elapsed = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"Training complete! Total time: {elapsed:.1f}s")
        print(f"Final results: Agent1={self.wins[0]}, Agent2={self.wins[1]}, Draws={self.draws}")
        print(f"Models saved: agent1_model.pt, agent2_model.pt")
        print(f"TensorBoard logs: {self.log_dir}")
        print(f"{'='*70}\n")
        
        if self.writer:
            self.writer.close()


def main():
    device = get_device()
    print(f"Using device: {device}\n")
    
    # Initialize environment
    env = ConnectFour(ncols=7, nrows=6, connect=4, render_mode=None)
    board_shape = (env.nrows, env.ncols)
    num_actions = env.ncols
    
    # Create agents with tuned hyperparameters for convergence
    print("Initializing DQN agents...\n")
    
    agent1 = DQNAgent(
        board_shape=board_shape,
        num_actions=num_actions,
        lr=1e-2,                    # Learning rate: conservative for stability
        gamma=0.99,                 # Discount: long-horizon planning
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.9995,       # Slow decay: more exploration
        hidden_dim=128,
        buffer_size=100000,         # Large buffer: experience averaging
        target_update=2000,         # Slow target updates: stability
        device=device
    )
    
    agent2 = DQNAgent(
        board_shape=board_shape,
        num_actions=num_actions,
        lr=1e-2,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.9995,
        hidden_dim=128,
        buffer_size=100000,
        target_update=2000,
        device=device
    )
    
    # Create trainer
    trainer = MultiAgentTrainerWithCheckpoints(
        env=env,
        agent1=agent1,
        agent2=agent2,
        num_episodes=100000,
        batch_size=64,
        log_dir='./runs'
    )
    
    # Train with freeze-block alternation to mitigate nonstationarity
    trainer.train(
        freeze_block=4000,          # Alternate every 1000 episodes
        print_every=100,
        checkpoint_every=500
    )
    
    env.close()


if __name__ == '__main__':
    main()
