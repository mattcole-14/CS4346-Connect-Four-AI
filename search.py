"""Depth-limited Minimax and alpha-beta search."""

from dataclasses import dataclass

from connect_four import MAX, MIN, has_won, is_draw, successor_states

WIN_SCORE = 1_000_000


@dataclass
class SearchStats:
    nodes_visited: int = 0
    nodes_expanded: int = 0
    cutoffs: int = 0


@dataclass
class SearchResult:
    move: int | None
    value: int
    stats: SearchStats


def neutral_evaluation(board):
    """Preserve the original baseline when no evaluator is supplied."""
    return 0


def minimax(board, depth, player, evaluate=neutral_evaluation):
    """Depth-limited Minimax without pruning.

    All values use MAX's perspective.
    Depth counts remaining individual moves.
    Expanded nodes generate children; visited nodes include leaves.
    Ties retain the first move in the engine's fixed MOVE_ORDER.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("Depth must be a nonnegative integer.")

    if isinstance(player, bool) or player not in (MAX, MIN):
        raise ValueError("Player must be MAX or MIN.")

    stats = SearchStats()

    def search(position, remaining, current_player):
        stats.nodes_visited += 1

        # Terminal outcomes take precedence over the depth limit.
        if has_won(position, MAX):
            return None, WIN_SCORE

        if has_won(position, MIN):
            return None, -WIN_SCORE

        if is_draw(position):
            return None, 0

        if remaining == 0:
            return None, evaluate(position)

        stats.nodes_expanded += 1
        best_move = None
        best_value = (
            float("-inf")
            if current_player == MAX
            else float("inf")
        )

        next_player = MIN if current_player == MAX else MAX

        for column, child in successor_states(position, current_player):
            _, value = search(
                child,
                remaining - 1,
                next_player,
            )

            improves = (
                value > best_value
                if current_player == MAX
                else value < best_value
            )

            # Strict comparison preserves the first move on ties.
            if improves:
                best_move = column
                best_value = value

        return best_move, best_value

    move, value = search(board, depth, player)
    return SearchResult(move, value, stats)


def alpha_beta(board, depth, player, evaluate=neutral_evaluation):
    """Depth-limited Minimax with alpha-beta pruning.

    Uses the same scoring, evaluator, depth convention, and move
    ordering as minimax(). Values are always from MAX's perspective.
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("Depth must be a nonnegative integer.")

    if isinstance(player, bool) or player not in (MAX, MIN):
        raise ValueError("Player must be MAX or MIN.")

    stats = SearchStats()

    def search(position, remaining, current_player, alpha, beta):
        stats.nodes_visited += 1

        # Terminal outcomes take precedence over the depth limit.
        if has_won(position, MAX):
            return None, WIN_SCORE

        if has_won(position, MIN):
            return None, -WIN_SCORE

        if is_draw(position):
            return None, 0

        if remaining == 0:
            return None, evaluate(position)

        stats.nodes_expanded += 1
        best_move = None
        best_value = (
            float("-inf")
            if current_player == MAX
            else float("inf")
        )

        next_player = MIN if current_player == MAX else MAX

        for column, child in successor_states(position, current_player):
            _, value = search(
                child,
                remaining - 1,
                next_player,
                alpha,
                beta,
            )

            improves = (
                value > best_value
                if current_player == MAX
                else value < best_value
            )

            # Strict comparison preserves the first move on ties.
            if improves:
                best_move = column
                best_value = value

            if current_player == MAX:
                alpha = max(alpha, best_value)
            else:
                beta = min(beta, best_value)

            if alpha >= beta:
                stats.cutoffs += 1
                break

        return best_move, best_value

    move, value = search(
        board,
        depth,
        player,
        float("-inf"),
        float("inf"),
    )

    return SearchResult(move, value, stats)