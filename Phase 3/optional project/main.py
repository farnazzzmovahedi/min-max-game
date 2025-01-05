import numpy as np
import pygame
import random

from game import AngryGame, PygameInit


def find_positions_between(hen_position, queen_position):
    """
    Find all grid positions between the hen and queen.

    Args:
    hen_position (tuple): (x, y) position of the hen.
    queen_position (tuple): (x, y) position of the queen.

    Returns:
    list of tuples: All grid positions between hen and queen, excluding their positions.
    """
    hen_x, hen_y = hen_position
    queen_x, queen_y = queen_position
    positions_between = []

    if hen_x == queen_x:  # Same row
        start_y, end_y = sorted([hen_y, queen_y])
        positions_between = [(hen_x, y) for y in range(start_y + 1, end_y)]
    
    elif hen_y == queen_y:  # Same column
        start_x, end_x = sorted([hen_x, queen_x])
        positions_between = [(x, hen_y) for x in range(start_x + 1, end_x)]
    
    elif abs(hen_x - queen_x) == abs(hen_y - queen_y):  # Same diagonal
        x_step = 1 if queen_x > hen_x else -1
        y_step = 1 if queen_y > hen_y else -1
        positions_between = [
            (hen_x + i * x_step, hen_y + i * y_step)
            for i in range(1, abs(hen_x - queen_x))
        ]

    return positions_between


def calculate_manhattan_distance(pos1, pos2):
    """
    Calculate Manhattan distance between two points.
    """
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def calculate_all_distances(hen_position: tuple, egg_positions: list[tuple]) -> list:
    distances = []
    for egg_position in egg_positions:
        distances.append(calculate_manhattan_distance(hen_position, egg_position))
    return distances


def evaluate_bird(grid, num_actions):
    queen_position = AngryGame.get_queen_position(grid)
    bird_position = AngryGame.get_bird_position(grid)
    hen_position = AngryGame.get_hen_position(grid)
    # hen_objectives = AngryGame.get_egg_coordinate(grid)
    game_score = AngryGame.calculate_score(grid, num_actions)
    score = game_score

    if game_score < 1100:
        return 0
    elif bird_position and hen_position:
        if queen_position:
            queen_dist = calculate_manhattan_distance(bird_position, queen_position)
        hen_dist = calculate_manhattan_distance(hen_position, bird_position)

        
        if not queen_position:
            return score + 300000
        score += 2000 * 1 / (queen_dist + 1)
        score += 1000 * 1 / (len(AngryGame.generate_queen_successors(grid)) + 1)
        # if hen_dist == 2 or queen_dist == 1:
        #     score += 700

        # if not AngryGame.is_queen_exists(grid):
        #     print("overr")
        #     score += 50000
    return score

def evaluate_hen(grid, num_actions):
    hen_pos = AngryGame.get_hen_position(grid)
    sling_pos = AngryGame.get_slingshot_position(grid)
    queen_pos = AngryGame.get_queen_position(grid)
    bird_pos = AngryGame.get_bird_position(grid)
    pig_positions = AngryGame.get_pig_coordinate(grid)
    score = AngryGame.calculate_score(grid, num_actions)
    egg_positions = AngryGame.get_egg_coordinate(grid)
    collected_eggs = 8 - len(egg_positions)

    # Reward for reaching the slingshot after collecting at least 7 eggs
    if (score >= 1300 or collected_eggs == 8) and hen_pos and sling_pos and queen_pos:
        dist_to_queen = calculate_manhattan_distance(hen_pos, queen_pos)
        dist_to_sling = calculate_manhattan_distance(hen_pos, sling_pos)
        dist_to_bird = calculate_manhattan_distance(hen_pos, bird_pos)
        if dist_to_bird:
            score += 600 * 1 / (dist_to_bird + 1)

        if dist_to_queen == 1:
            score += 500
        score += 1000 * 1 / (len(AngryGame.generate_hen_successors(grid)) + 1)

    # Encourage collecting eggs if fewer than 7 are collected
    elif score < 1300 and sling_pos and hen_pos:
        for egg_pos in AngryGame.get_egg_coordinate(grid):
            if hen_pos:
                score += 300 * 1 / ((abs(hen_pos[0] - egg_pos[0]) + abs(hen_pos[1] - egg_pos[1])) + 1)

        dist_to_sling = abs(hen_pos[0] - sling_pos[0]) + abs(hen_pos[1] - sling_pos[1])
        score += 300 * 1 / (dist_to_sling + 1)
        # Penalty for getting closer to the Queen Pig
        if hen_pos and queen_pos:
            dist_to_queen = abs(hen_pos[0] - queen_pos[0]) + abs(hen_pos[1] - queen_pos[1])
            # if (dist_to_queen < 6) and (dist_to_queen >= 4):
            #     score -= 400 * 1 / (dist_to_queen + 1) # Larger penalty for being closer to the Queen Pig
            if dist_to_queen < 2:
                score -= 790 * 1 / (dist_to_queen + 1) # Larger penalty for being closer to the Queen Pig

    # if hen_pos:
    #     for pig_pos in pig_positions:
    #         score += 1 * (abs(hen_pos[0] - pig_pos[0]) + abs(hen_pos[1] - pig_pos[1]))

    return score


def minimax_bird(grid, num_actions, depth, player_kind: int):
    if depth == 0 or AngryGame.is_win(grid) or AngryGame.is_lose(grid, num_actions):
        return evaluate_bird(grid, num_actions), None

    if player_kind == 0:
        max_eval = float('-inf')
        best_action = None

        for successor, action in AngryGame.generate_hen_successors(grid):
            eval_score, _ = minimax_bird(
                successor,
                num_actions + 1,
                depth - 1,
                player_kind=1,
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_action = action

        return max_eval, best_action

    elif player_kind == 1:
        max_eval = float('-inf')
        best_action = None

        for successor, action in AngryGame.generate_bird_successors(grid):
            eval_score, _ = minimax_bird(
                successor,
                num_actions + 1,
                depth - 1,
                player_kind=2,
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_action = action

        return max_eval, best_action

    else:
        min_eval = float('inf')
        for successor, _ in AngryGame.generate_queen_successors(grid):
            eval_score, _ = minimax_bird(
                successor, num_actions, depth - 1, player_kind=0,
            )
            min_eval = min(min_eval, eval_score)

        return min_eval, None


def minimax_hen(grid, num_actions, depth, player_kind: int):
    if depth == 0 or AngryGame.is_win(grid) or AngryGame.is_lose(grid, num_actions):
        return evaluate_hen(grid, num_actions), None

    if player_kind == 0:  # Hen's turn
        max_eval = float('-inf')
        best_action = None

        for successor, action in AngryGame.generate_hen_successors(grid):

            eval_score, _ = minimax_hen(
                successor,
                num_actions + 1,
                depth - 1,
                1,
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_action = action


        return max_eval, best_action

    elif player_kind == 1:
        max_eval = float('-inf')
        best_action = None
        for successor, action in AngryGame.generate_bird_successors(grid):

            eval_score, _ = minimax_hen(
                successor,
                num_actions + 1,
                depth - 1,
                2,
            )

            if eval_score > max_eval:
                max_eval = eval_score
                best_action = action

        return max_eval, best_action
    else:  # Queen Pig's turn
        min_eval = float('inf')
        for successor, _ in AngryGame.generate_queen_successors(grid):
            eval_score, _ = minimax_hen(
                successor, num_actions, depth - 1, 0
            )
            min_eval = min(min_eval, eval_score)

        return min_eval, None


if __name__ == "__main__":

    env = AngryGame(template='hard')

    screen, clock = PygameInit.initialization()
    FPS = 20

    env.reset()
    counter = 0

    running = True
    while running:
        if AngryGame.is_win(env.grid) or AngryGame.is_lose(env.grid, env.num_actions):
           running = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

        if counter % 3 == 0:
            _, action = minimax_hen(env.grid, env.num_actions, depth=7, player_kind=0)
            env.hen_step(action)
            env.render(screen)
            if AngryGame.is_win(env.grid):
                running = False

        if counter % 3 == 1:
            _, action = minimax_bird(env.grid, env.num_actions, depth=7, player_kind=1)
            env.bird_step(action)
            env.render(screen)
            if AngryGame.is_win(env.grid):
                running = False

        if counter % 3 == 2:
            env.queen_step()
            env.render(screen)
            if AngryGame.is_lose(env.grid, env.num_actions):
                running = False

        counter += 1
        pygame.display.flip()
        clock.tick(FPS)
        print(f'Current Score == {AngryGame.calculate_score(env.grid, env.num_actions)}')

    pygame.quit()
