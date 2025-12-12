"""
Evaluation and testing utilities for trained DQN agents.

Provides functions to evaluate trained agents, play games visually,
and benchmark agent performance. Supports interactive human vs AI play.
"""

import numpy as np
import sys
from pathlib import Path
from typing import Optional, Tuple
import pygame

# Add environment to path
sys.path.insert(0, str(Path(__file__).parent / 'environment'))
from env import ConnectFour
from dqn_agent import DQNAgent


class DQNEvaluator:
    """
    Evaluator for trained DQN agents in Connect-Four.
    
    Provides methods to test agents against each other or against
    heuristic opponents.
    """
    
    def __init__(self, env: ConnectFour):
        """
        Initialize the evaluator.
        
        Args:
            env: Connect-Four environment instance
        """
        self.env = env
    
    def get_valid_actions(self, state: np.ndarray) -> list:
        """
        Get list of valid actions (columns that aren't full).
        
        Args:
            state: Current game state
            
        Returns:
            List of valid column indices
        """
        valid_actions = []
        for col in range(state.shape[1]):
            if np.sum(state[:, col] > 0) < state.shape[0]:
                valid_actions.append(col)
        return valid_actions
    
    def play_game(self, 
                  agent1: DQNAgent, 
                  agent2: Optional[DQNAgent] = None,
                  render: bool = False,
                  verbose: bool = True) -> dict:
        """
        Play a game between two agents or between agent and random opponent.
        
        Args:
            agent1: First agent (always Player 1)
            agent2: Second agent (Player 2). If None, uses random opponent
            render: Whether to render the game
            verbose: Whether to print game details
            
        Returns:
            Dictionary with game results
        """
        state = self.env.reset()
        done = False
        player_turn = 0  # 0 for Player 1, 1 for Player 2
        move_count = 0
        max_moves = state.shape[0] * state.shape[1]
        
        agents = [agent1, agent2]
        
        if verbose:
            print("\n=== Game Started ===")
            print(f"Player 1: {'DQN Agent'} vs Player 2: {'DQN Agent' if agent2 else 'Random'}")
        
        while not done and move_count < max_moves:
            valid_actions = self.get_valid_actions(state)
            
            if player_turn == 0:
                # Agent 1 moves
                action = agent1.select_action(state, valid_actions)
            else:
                # Agent 2 moves or random opponent
                if agent2 is not None:
                    action = agent2.select_action(state, valid_actions)
                else:
                    action = np.random.choice(valid_actions)
            
            current_player = player_turn + 1
            next_state, rewards, done = self.env.step(action, player=current_player)
            
            if verbose:
                print(f"Move {move_count + 1}: Player {current_player} places at column {action}")
            
            state = next_state
            player_turn = 1 - player_turn
            move_count += 1
            
            if render:
                self.env.render()
        
        # Determine result
        winner = 0
        agent1_reward, agent2_reward = rewards if len(rewards) == 2 else (rewards[0], 0)
        
        if agent1_reward > 0:
            winner = 1
        elif agent2_reward > 0:
            winner = 2
        
        result = {
            'winner': winner,
            'total_moves': move_count,
            'agent1_reward': agent1_reward,
            'agent2_reward': agent2_reward
        }
        
        if verbose:
            if winner == 0:
                print("Result: DRAW")
            else:
                print(f"Result: Player {winner} WINS")
        
        return result
    
    def play_interactive_game(self,
                             agent1: DQNAgent,
                             agent2: DQNAgent,
                             human_player: int = 1,
                             verbose: bool = True) -> dict:
        """
        Play an interactive game where a human plays against DQN agents.
        
        Args:
            agent1: First agent (Player 1)
            agent2: Second agent (Player 2)
            human_player: Which player is human (1 or 2)
            verbose: Whether to print game details
            
        Returns:
            Dictionary with game results
        """
        state = self.env.reset()
        done = False
        player_turn = 0  # 0 for Player 1, 1 for Player 2
        move_count = 0
        max_moves = state.shape[0] * state.shape[1]
        
        # Initialize rewards to avoid UnboundLocalError
        agent1_reward = 0
        agent2_reward = 0
        
        human_symbol = "Human"
        ai_symbol = "AI Agent"
        
        if verbose:
            print("\n=== Interactive Game Started ===")
            print(f"Player 1: {human_symbol if human_player == 1 else ai_symbol}")
            print(f"Player 2: {ai_symbol if human_player == 1 else human_symbol}")
            print("\nClick on a column to place your piece (Human player)")
            print("Press 'ESC' to quit\n")
        
        running = True
        while not done and move_count < max_moves and running:
            current_player = player_turn + 1
            is_human_turn = (current_player == human_player)
            valid_actions = self.get_valid_actions(state)
            
            if is_human_turn:
                # Get human input through mouse click
                action = self._get_human_action(valid_actions)
                if action is None:  # User quit
                    running = False
                    break
                if verbose:
                    print(f"Move {move_count + 1}: Player {current_player} (Human) places at column {action}")
            else:
                # AI makes a move
                if player_turn == 0:
                    action = agent1.select_action(state, valid_actions)
                else:
                    action = agent2.select_action(state, valid_actions)
                if verbose:
                    print(f"Move {move_count + 1}: Player {current_player} (AI) places at column {action}")
            
            next_state, rewards, done = self.env.step(action, player=current_player)
            # Unpack rewards properly
            if isinstance(rewards, tuple) and len(rewards) == 2:
                agent1_reward, agent2_reward = rewards
            else:
                agent1_reward = rewards[0] if hasattr(rewards, '__getitem__') else 0
                agent2_reward = 0
            
            state = next_state
            player_turn = 1 - player_turn
            move_count += 1
        
        # Determine result
        winner = 0
        if agent1_reward > 0:
            winner = 1
        elif agent2_reward > 0:
            winner = 2
        
        result = {
            'winner': winner,
            'total_moves': move_count,
            'agent1_reward': agent1_reward,
            'agent2_reward': agent2_reward
        }
        
        if running and verbose:
            if winner == 0:
                print("\nResult: DRAW")
            else:
                human_won = (winner == human_player)
                print(f"\nResult: {'Human' if human_won else 'AI'} WINS!")
            
            # Wait for user to close the window
            print("\nPress ESCAPE or close the window to continue...")
            waiting = True
            while waiting:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        waiting = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            waiting = False
                pygame.time.wait(50)  # Prevent CPU spinning
        
        return result
    
    def _get_human_action(self, valid_actions: list) -> Optional[int]:
        """
        Get the column choice from human player using mouse input.
        
        Args:
            valid_actions: List of valid column indices
            
        Returns:
            Selected column index, or None if user quits
        """
        waiting_for_input = True
        clock = pygame.time.Clock()
        
        while waiting_for_input:
            clock.tick(30)  # 30 FPS to prevent CPU spinning
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
                
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return None
                
                if event.type == pygame.MOUSEBUTTONDOWN:
                    mouse_pos = event.pos
                    if hasattr(self.env, 'renderer') and self.env.renderer is not None:
                        entry_pos = self.env.renderer.position_to_entry(mouse_pos)
                        
                        if entry_pos is not None:
                            row, col = entry_pos
                            if col in valid_actions:
                                return col
                            else:
                                print(f"Column {col} is full! Please choose another column.")
        
        return None
    
    def evaluate_agents(self, 
                       agent1: DQNAgent, 
                       agent2: Optional[DQNAgent] = None,
                       num_games: int = 10,
                       verbose: bool = True) -> dict:
        """
        Evaluate agent performance over multiple games.
        
        Args:
            agent1: First agent (Player 1)
            agent2: Second agent (Player 2). If None, uses random opponent
            num_games: Number of games to play
            verbose: Whether to print progress
            
        Returns:
            Dictionary with evaluation statistics
        """
        # Agents are already set to epsilon=0 at load time
        results = []
        
        if verbose:
            opponent = "DQN Agent" if agent2 else "Random Opponent"
            print(f"\nEvaluating Agent 1 vs {opponent} ({num_games} games)...\n")
        
        for i in range(num_games):
            game_result = self.play_game(agent1, agent2, render=False, verbose=False)
            results.append(game_result)
            
            if verbose and (i + 1) % 5 == 0:
                print(f"Completed {i + 1}/{num_games} games")
        
        # Calculate statistics
        agent1_wins = sum(1 for r in results if r['winner'] == 1)
        agent2_wins = sum(1 for r in results if r['winner'] == 2)
        draws = sum(1 for r in results if r['winner'] == 0)
        avg_moves = np.mean([r['total_moves'] for r in results])
        
        stats = {
            'agent1_wins': agent1_wins,
            'agent2_wins': agent2_wins,
            'draws': draws,
            'agent1_win_rate': agent1_wins / num_games,
            'agent2_win_rate': agent2_wins / num_games,
            'draw_rate': draws / num_games,
            'avg_game_length': avg_moves
        }
        
        if verbose:
            print("\n=== Evaluation Results ===")
            print(f"Agent 1 Wins: {stats['agent1_wins']}/{num_games} ({stats['agent1_win_rate']:.1%})")
            print(f"Agent 2 Wins: {stats['agent2_wins']}/{num_games} ({stats['agent2_win_rate']:.1%})")
            print(f"Draws: {stats['draws']}/{num_games} ({stats['draw_rate']:.1%})")
            print(f"Average Game Length: {stats['avg_game_length']:.1f} moves\n")
        
        return stats
    
    def benchmark_agent(self, agent1: DQNAgent, agent2: DQNAgent, num_games: int = 100) -> dict:
        """
        Benchmark agent1 against agent2.
        
        Args:
            agent1: First agent (Player 1)
            agent2: Second agent (Player 2)
            num_games: Number of benchmark games
            
        Returns:
            Dictionary with benchmark statistics
        """
        print(f"\nBenchmarking Agent 1 vs Agent 2 ({num_games} games)...")
        
        stats = self.evaluate_agents(agent1, agent2=agent2, num_games=num_games, verbose=True)
        
        return stats


def main():
    """
    Main evaluation script with options for interactive play.
    """
    print("="*60)
    print("Connect-Four DQN Agent Evaluation")
    print("="*60)
    
    # Initialize environment
    env = ConnectFour(ncols=7, nrows=6, connect=4, render_mode=None)
    board_shape = (env.nrows, env.ncols)
    num_actions = env.ncols
    
    # Create evaluator
    evaluator = DQNEvaluator(env)
    
    # Load trained agents
    print("Loading trained agents...")
    agent1 = DQNAgent(board_shape, num_actions)
    agent2 = DQNAgent(board_shape, num_actions)
    
    try:
        agent1.load('agent1_model.pt')
        agent2.load('agent2_model.pt')
        agent1.epsilon = 0  # Always use greedy policy for evaluation
        agent2.epsilon = 0  # Always use greedy policy for evaluation
        print("Both agents loaded successfully!\n")
    except FileNotFoundError:
        print("Trained model not found. Please train agents first using train_dqn.py\n")
        env.close()
        return
    
    # Menu loop
    while True:
        print("\n" + "="*60)
        print("Select an option:")
        print("1. Play against AI (you are Player 1)")
        print("2. Play against AI (you are Player 2)")
        print("3. Watch AI play against Random opponent")
        print("4. Benchmark AI against Random (multiple games)")
        print("5. Exit")
        print("="*60)
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            # Human as Player 1
            print("\nStarting game: You (Player 1) vs AI (Player 2)")
            print("Initializing interactive board...")
            
            # Create environment with rendering
            env_interactive = ConnectFour(
                ncols=7, nrows=6, connect=4, 
                render_mode='human',
                screen_width=800,
                screen_height=600,
                voffset=50
            )
            evaluator_interactive = DQNEvaluator(env_interactive)
            
            result = evaluator_interactive.play_interactive_game(agent1, agent2, human_player=1, verbose=True)
            
            env_interactive.close()
        
        elif choice == '2':
            # Human as Player 2
            print("\nStarting game: AI (Player 1) vs You (Player 2)")
            print("Initializing interactive board...")
            
            # Create environment with rendering
            env_interactive = ConnectFour(
                ncols=7, nrows=6, connect=4,
                render_mode='human',
                screen_width=800,
                screen_height=600,
                voffset=50
            )
            evaluator_interactive = DQNEvaluator(env_interactive)
            
            result = evaluator_interactive.play_interactive_game(agent1, agent2, human_player=2, verbose=True)
            
            env_interactive.close()
        
        elif choice == '3':
            # Watch AI play
            print("\nStarting game: AI vs Random opponent")
            print("Initializing board...")
            
            # Create environment with rendering
            env_interactive = ConnectFour(
                ncols=7, nrows=6, connect=4,
                render_mode='human',
                screen_width=800,
                screen_height=600,
                voffset=50
            )
            evaluator_interactive = DQNEvaluator(env_interactive)
            
            result = evaluator_interactive.play_game(agent1, agent2=agent2, render=True, verbose=True)
            
            env_interactive.close()
        
        elif choice == '4':
            # Benchmark
            print("\nBenchmarking AI agent vs Random opponent...")
            num_games = int(input("Enter number of games (default 20): ") or "20")
            stats = evaluator.benchmark_agent(agent1, agent2=agent2, num_games=num_games)
        
        elif choice == '5':
            print("\nExiting evaluation. Goodbye!")
            break
        
        else:
            print("\nInvalid choice. Please try again.")
    
    env.close()


if __name__ == '__main__':
    main()
