import numpy as np
import pygame
from game import AngryGame, PygameInit
from scipy.sparse.csgraph import minimum_spanning_tree
evaluation_counter = 0

def calculate_manhattan_distance(pos1, pos2):
    """
    Calculate Manhattan distance between two points.
    """
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

def calculate_mst(nodes):
    """
    Calculate the MST cost for a set of nodes using Manhattan distances.
    """
    num_nodes = len(nodes)
    # Create a distance matrix
    distance_matrix = np.zeros((num_nodes, num_nodes))

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                distance_matrix[i][j] = calculate_manhattan_distance(nodes[i], nodes[j])
            else:
                distance_matrix[i][j] = 0

    # Compute MST using scipy
    mst_matrix = minimum_spanning_tree(distance_matrix)
    mst_cost = mst_matrix.sum()

    return mst_cost

def get_grid_value(grid, position):
    """
    Returns the value of the grid at a given position.
    Assumes grid is a 2D list (list of lists).
    """
    if position is None:
        return None
    x, y = position
    return grid[x][y]  # Correct indexing for a 2D list

# def evaluate(grid, num_actions, collected_eggs):
#     """
#     Enhanced heuristic function to evaluate the grid.
#     Includes stronger penalties for oscillation and rewards for reaching the slingshot.
#     """
#     # global evaluation_counter
#     # evaluation_counter += 1
#     prev_collected_eggs = collected_eggs
#     hen_pos = AngryGame.get_hen_position(grid)
#     sling_pos = AngryGame.get_slingshot_position(grid)
#     queen_pos = AngryGame.get_queen_position(grid)
#     pig_positions = AngryGame.get_pig_coordinate(grid)
#     score = AngryGame.calculate_score(grid, num_actions)
#     egg_positions = AngryGame.get_egg_coordinate(grid)
#     # print("SCORE", score)
#
#     # If score exceeds 1300, prioritize nearest egg heavily
#     if score < 1300 and hen_pos and sling_pos:
#         # if collected_eggs != prev_collected_eggs:
#
#         nearest_egg = None
#         min_distance = float('inf')
#
#         # Find the nearest egg
#         for egg_pos in egg_positions:
#             dist = calculate_manhattan_distance(hen_pos, egg_pos)
#             if dist < min_distance:
#                 min_distance = dist
#                 nearest_egg = egg_pos
#         # print("nearest_egg", nearest_egg)
#
#         score -= 200 * min_distance # Encourage moving towards nearest egg
#
#
#     elif score >= 1300 and sling_pos:
#         dist_to_sling = abs(hen_pos[0] - sling_pos[0]) + abs(hen_pos[1] - sling_pos[1])
#
#         score -= 20 * dist_to_sling  # Encourage getting closer to the slingshot
#
#     # Avoid proximity to pigs
#     if hen_pos:
#         for pig_pos in pig_positions:
#             score += 5 * (abs(hen_pos[0] - pig_pos[0]) + abs(hen_pos[1] - pig_pos[1]))
#
#     if hen_pos and queen_pos:
#         dist_to_queen = abs(hen_pos[0] - queen_pos[0]) + abs(hen_pos[1] - queen_pos[1])
#         score -= 50 * dist_to_queen
#
#     return score


def evaluate(grid, num_actions, collected_eggs):
    """
    Enhanced heuristic function to evaluate the grid.
    """
    # global evaluation_counter
    # evaluation_counter += 1
    hen_pos = AngryGame.get_hen_position(grid)
    sling_pos = AngryGame.get_slingshot_position(grid)
    queen_pos = AngryGame.get_queen_position(grid)
    pig_positions = AngryGame.get_pig_coordinate(grid)
    score = AngryGame.calculate_score(grid, num_actions)

    # Encourage collecting eggs if fewer than 7 are collected
    if score < 1400 and sling_pos and hen_pos:
        # step_penalty = 2 ** (num_actions / 25)  # Increases more steeply as steps increase
        # score -= 50 * step_penalty
        for egg_pos in AngryGame.get_egg_coordinate(grid):
            if hen_pos:
                score += 300 * 1 / ((abs(hen_pos[0] - egg_pos[0]) + abs(hen_pos[1] - egg_pos[1])) + 1)

        dist_to_sling = abs(hen_pos[0] - sling_pos[0]) + abs(hen_pos[1] - sling_pos[1])
        if dist_to_sling < 3:
            score += (dist_to_sling + 100)

    # Reward for reaching the slingshot after collecting at least 7 eggs
    elif (score >= 1400 or collected_eggs == 8) and hen_pos and sling_pos:
        dist_to_sling = abs(hen_pos[0] - sling_pos[0]) + abs(hen_pos[1] - sling_pos[1])
        score += 800 * 1 / (dist_to_sling + 1)  # Encourage getting closer to the slingshot

    # Avoid proximity to pigs
    if hen_pos:
        for pig_pos in pig_positions:
            score += 5 * (abs(hen_pos[0] - pig_pos[0]) + abs(hen_pos[1] - pig_pos[1]))

    # Penalty for getting closer to the Queen Pig
    if hen_pos and queen_pos:
        dist_to_queen = abs(hen_pos[0] - queen_pos[0]) + abs(hen_pos[1] - queen_pos[1])
        if (dist_to_queen < 6) and (dist_to_queen >= 4):
            score -= 100 * 1 / (dist_to_queen + 1) # Larger penalty for being closer to the Queen Pig
        if dist_to_queen < 4:
            score -= 790 * 1 / (dist_to_queen + 1) # Larger penalty for being closer to the Queen Pig

    return score


def minimax(grid, num_actions, depth, is_max_player, alpha, beta, collected_eggs):
    """
    Minimax algorithm with alpha-beta pruning, tracking collected eggs.
    """
    if depth == 0 or AngryGame.is_win(grid) or AngryGame.is_lose(grid, num_actions):
        return evaluate(grid, num_actions, collected_eggs), None

    if is_max_player:  # Hen's turn
        max_eval = float('-inf')
        best_action = None
        for successor, action in AngryGame.generate_hen_successors(grid):
            # Check if the action collects an egg
            hen_pos = AngryGame.get_hen_position(successor)
            egg_collected = get_grid_value(successor, hen_pos) == 'E' if hen_pos else False

            eval_score, _ = minimax(
                successor,
                num_actions + 1,
                depth - 1,
                False,
                alpha,
                beta,
                collected_eggs + (1 if egg_collected else 0)
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_action = action

            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break

        return max_eval, best_action

    else:  # Queen Pig's turn
        min_eval = float('inf')
        for successor, _ in AngryGame.generate_queen_successors(grid):
            eval_score, _ = minimax(
                successor, num_actions, depth - 1, True, alpha, beta, collected_eggs
            )
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, None


def main():
    """
    Main function to run the AngryGame simulation.
    """
    env = AngryGame(template='test10')
    screen, clock = PygameInit.initialization()
    FPS = 20
    env.reset()
    counter = 0
    running = True

    # Track the last 5 positions to detect oscillation
    previous_positions = []

    while running:
        if AngryGame.is_win(env.grid) or AngryGame.is_lose(env.grid, env.num_actions):
            running = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        if counter % 2 == 0:  # Hen's turn
            _, action = minimax(
                env.grid,
                env.num_actions,
                depth=8,
                is_max_player=True,
                alpha=float('-inf'),
                beta=float('inf'),
                collected_eggs=env.collected_eggs
            )

            if action is not None:
                env.hen_step(action)

            env.render(screen)
            if AngryGame.is_win(env.grid):
                running = False

        else:  # Queen Pig's turn
            env.queen_step()
            env.render(screen)
            if AngryGame.is_lose(env.grid, env.num_actions):
                running = False

        counter += 1
        pygame.display.flip()
        clock.tick(FPS)
        print(
            f'Current Score: {AngryGame.calculate_score(env.grid, env.num_actions)} | Eggs Collected: {env.collected_eggs} | Number of Actions: {env.num_actions}'
        )

    pygame.quit()


if __name__ == "__main__":
    main()

