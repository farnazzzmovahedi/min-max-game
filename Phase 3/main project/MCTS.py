import random
import math
from copy import deepcopy
from game import AngryGame, PygameInit
import numpy as np
import pygame

def get_grid_value(grid, position):
    """
    Returns the value of the grid at a given position.
    Assumes grid is a 2D list (list of lists).
    """
    if position is None:
        return None
    x, y = position
    return tuple([x, y])  # Correct indexing for a 2D list



class MCTSNode:
    def __init__(self, state, num_actions, collected_eggs, parent=None):
        self.state = deepcopy(state)  # Game grid
        self.num_actions = num_actions  # Actions taken so far
        self.collected_eggs = collected_eggs  # Eggs collected
        self.parent = parent  # Parent node
        self.children = []  # List of child nodes
        self.visits = 0  # Number of visits
        self.wins = 0  # Accumulated score

    def is_fully_expanded(self):
        # Check if all possible actions have been explored
        return len(self.children) == len(self.get_valid_actions())

    def get_valid_actions(self):
        # Get possible actions for the hen
        return AngryGame.generate_hen_successors(self.state)

    def expand(self):
        # Add a new child node for an unexplored action
        for successor, action in self.get_valid_actions():
            if not any(child.state == successor for child in self.children):
                child_node = MCTSNode(successor, self.num_actions + 1, self.collected_eggs, parent=self)
                self.children.append((child_node, action))
                return child_node, action
        return None, None

    def best_child(self, exploration_param=1.4):
        # Use UCB to select the best child node
        return max(
            self.children,
            key=lambda child: (
                child[0].wins / (child[0].visits + 1e-6) +
                exploration_param * math.sqrt(math.log(self.visits + 1) / (child[0].visits + 1e-6))
            )
        )

    def backpropagate(self, result):
        # Update win and visit counts
        self.visits += 1
        self.wins += result
        if self.parent:
            self.parent.backpropagate(result)


def simulate(state, num_actions, collected_eggs):
    """
    Perform a random playout from the current state.
    """
    while not AngryGame.is_win(state) and not AngryGame.is_lose(state, num_actions):
        successors = AngryGame.generate_hen_successors(state)
        if not successors:
            break
        random_successor, _ = random.choice(successors)
        state = random_successor
        num_actions += 1
        hen_pos = AngryGame.get_hen_position(state)
        if hen_pos and get_grid_value(state, hen_pos) == 'E':  # Collect an egg
            collected_eggs += 1

    return AngryGame.calculate_score(state, num_actions)  # Return the score from the simulation

def mcts(initial_state, num_actions, collected_eggs, iterations=100):
    """
    Monte Carlo Tree Search.
    """
    root = MCTSNode(initial_state, num_actions, collected_eggs)

    for _ in range(iterations):
        node = root

        # Selection
        while node.is_fully_expanded() and node.children:
            node, _ = node.best_child()

        # Expansion
        if not node.is_fully_expanded():
            node, _ = node.expand()

        # Simulation
        result = simulate(node.state, node.num_actions, node.collected_eggs)

        # Backpropagation
        node.backpropagate(result)

    # Return the action leading to the best child node
    _, best_action = root.best_child(exploration_param=0)
    return best_action


def main():
    """
    Main function to run the AngryGame simulation with MCTS.
    """
    env = AngryGame(template='simple')
    screen, clock = PygameInit.initialization()
    FPS = 30
    env.reset()
    counter = 0
    running = True
    collected_eggs = 0

    while running:
        if AngryGame.is_win(env.grid) or AngryGame.is_lose(env.grid, env.num_actions):
            running = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        if counter % 2 == 0:  # Hen's turn
            action = mcts(env.grid, env.num_actions, collected_eggs, iterations=100)
            if action is not None:
                env.hen_step(action)
                env.render(screen)

        else:  # Queen Pig's turn
            env.queen_step()
            env.render(screen)

        counter += 1
        pygame.display.flip()
        clock.tick(FPS)
        print(f'Current Score: {AngryGame.calculate_score(env.grid, env.num_actions)} | Eggs Collected: {collected_eggs}')

    pygame.quit()


if __name__ == "__main__":
    main()
