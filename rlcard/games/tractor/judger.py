''' Tractor Judger class
'''
import collections

from rlcard.games.tractor.utils import (
    str2cards, card_str, get_card_key,
    is_trump, is_permanent_trump, is_joker,
    get_trump_rank, get_side_suit_rank,
    SINGLE, PAIR, TRACTOR, get_pattern_type, is_same_card,
    generate_lead_actions, generate_follow_actions,
    get_lead_suit, count_points, calculate_upgrade,
    RANK_ORDER,
)


class TractorJudger:
    ''' Judger for the tractor game.

    Responsible for:
    - Determining legal actions for players
    - Judging trick winners
    - Calculating scores and upgrades
    '''

    def __init__(self, np_random):
        self.np_random = np_random

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------

    def get_legal_actions(self, player, game_public):
        ''' Get all legal actions for a player in the current game state.

        Args:
            player (TractorPlayer): The player
            game_public (dict): Public game state

        Returns:
            list: List of legal action strings
        '''
        stage = game_public['stage']

        if stage == 'BIDDING':
            return self._get_bidding_actions(player, game_public)
        elif stage == 'BURYING':
            return self._get_burying_actions(player, game_public)
        elif stage == 'PLAYING':
            return self._get_playing_actions(player, game_public)
        else:
            return []

    def _get_bidding_actions(self, player, game_public):
        ''' Get legal bidding actions with competitive multi-player bidding.

        Players can pass or bid a higher score with any trump suit.
        Bid levels: 80, 85, 90, 95, 100.
        Trump suits: S, H, D, C, NT.
        '''
        actions = ['pass']
        current_bid = game_public.get('bid_score', 80)
        dealer = game_public.get('dealer')

        if dealer is None:
            # No bid yet: can bid at least 80
            min_bid = 80
        else:
            # Must bid higher than current
            min_bid = current_bid + 5

        for score in [80, 85, 90, 95, 100]:
            if score >= min_bid:
                for suit in ['S', 'H', 'D', 'C', 'NT']:
                    actions.append(f'bid_{score}_{suit}')

        return actions

    def _get_burying_actions(self, player, game_public):
        ''' Get legal burying actions.

        Simplified: bury 8 specific cards from hand.
        For now, just allow any 8 cards to be buried.
        '''
        # Simplified: auto-bury the 8 cards that were added from bottom
        # Actually, we need a way to select 8 cards. For simplicity,
        # just provide a single action that buries cards picked by a simple heuristic.
        return ['bury_done']

    def _get_playing_actions(self, player, game_public):
        ''' Get legal playing actions for current trick. '''
        trick_cards = game_public.get('trick_cards', [None, None, None, None])
        trick_suits = game_public.get('trick_suits', [None, None, None, None])

        trump_suit = game_public['trump_suit']
        level_card_rank = game_public['level_card']

        hand = player.current_hand

        # Check if this player is the leader (no cards played in trick yet)
        is_leader = all(tc is None for tc in trick_cards)

        if is_leader:
            other_hands_raw = game_public.get('other_hands', [])
            other_hands = [
                str2cards(oh) for oh in other_hands_raw if oh
            ]
            return generate_lead_actions(hand, trump_suit, level_card_rank,
                                         other_hands=other_hands)
        else:
            # Find the lead (first non-None entry in trick_cards)
            lead_idx = None
            for i, tc in enumerate(trick_cards):
                if tc is not None:
                    lead_idx = i
                    break

            lead_action = trick_cards[lead_idx]
            lead_suit = trick_suits[lead_idx]
            return generate_follow_actions(
                hand, lead_action, lead_suit,
                trump_suit, level_card_rank
            )

    # ------------------------------------------------------------------
    # Trick judgment
    # ------------------------------------------------------------------

    def judge_trick(self, trick_cards, trick_suits, trump_suit, level_card_rank):
        ''' Determine the winner of a trick.

        Args:
            trick_cards (list): List of 4 action strings (one per player)
            trick_suits (list): List of 4 lead suits
            trump_suit (str): Current trump suit
            level_card_rank (str): Current level card rank

        Returns:
            int: Player ID of the trick winner
        '''
        best_player = None
        best_cards = None
        best_is_trump = False
        best_trump_rank = None
        best_suit_rank = None

        for pid, (action_str, lead_suit) in enumerate(zip(trick_cards, trick_suits)):
            if action_str is None:
                continue

            cards = str2cards(action_str)
            is_t = _cards_are_trump(cards, trump_suit, level_card_rank)

            if best_player is None:
                best_player = pid
                best_cards = cards
                best_is_trump = is_t
                if is_t:
                    best_trump_rank = min(
                        get_trump_rank(c, trump_suit, level_card_rank)
                        for c in cards
                    )
                else:
                    best_suit_rank = min(
                        get_side_suit_rank(c, level_card_rank)
                        for c in cards
                    )
                continue

            if is_t and not best_is_trump:
                # Trump beats non-trump
                best_player = pid
                best_cards = cards
                best_is_trump = True
                best_trump_rank = min(
                    get_trump_rank(c, trump_suit, level_card_rank)
                    for c in cards
                )
                best_suit_rank = None
            elif not is_t and best_is_trump:
                # Non-trump loses to trump
                continue
            elif is_t and best_is_trump:
                # Both trump: compare trump ranks
                cur_trump_rank = min(
                    get_trump_rank(c, trump_suit, level_card_rank)
                    for c in cards
                )
                if cur_trump_rank < best_trump_rank:
                    best_player = pid
                    best_cards = cards
                    best_trump_rank = cur_trump_rank
                elif cur_trump_rank == best_trump_rank:
                    # Compare pair/tractor vs single: pair beats single
                    cur_pattern = get_pattern_type(cards, trump_suit, level_card_rank)
                    best_pattern = get_pattern_type(best_cards, trump_suit, level_card_rank)
                    if cur_pattern in (PAIR, TRACTOR) and best_pattern not in (PAIR, TRACTOR):
                        best_player = pid
                        best_cards = cards
                        best_trump_rank = cur_trump_rank
            else:
                # Both non-trump: must be same suit as best to compare
                cur_suit = cards[0].suit
                best_suit = best_cards[0].suit
                # If current play is different suit from best, it cannot beat best
                if cur_suit != best_suit:
                    continue
                cur_suit_rank = min(
                    get_side_suit_rank(c, level_card_rank)
                    for c in cards
                )
                if cur_suit_rank < best_suit_rank:
                    best_player = pid
                    best_cards = cards
                    best_suit_rank = cur_suit_rank
                elif cur_suit_rank == best_suit_rank:
                    cur_pattern = get_pattern_type(cards, trump_suit, level_card_rank)
                    best_pattern = get_pattern_type(best_cards, trump_suit, level_card_rank)
                    if cur_pattern in (PAIR, TRACTOR) and best_pattern not in (PAIR, TRACTOR):
                        best_player = pid
                        best_cards = cards
                        best_suit_rank = cur_suit_rank

        return best_player

    # ------------------------------------------------------------------
    # Score calculation
    # ------------------------------------------------------------------

    def calculate_final_scores(self, players, bottom_cards, bid_score,
                                trump_suit, level_card_rank):
        ''' Calculate final scores and determine winner.

        Returns:
            tuple: (winner, opponent_score, levels)
        '''
        # Count points collected by opponent side
        opponent_score = 0
        for player in players:
            if player.role == 'opponent':
                opponent_score += count_points(player.collected_cards)

        # Check who won the last trick (for bottom card scoring)
        # bottom cards are handled in round/game logic
        return calculate_upgrade(bid_score, opponent_score)

    # ------------------------------------------------------------------
    # Burying helper
    # ------------------------------------------------------------------

    def auto_bury(self, player, bottom_cards, trump_suit, level_card_rank):
        ''' Simple auto-bury: bury 8 smallest non-trump cards.

        In the simplified version, we bury the 8 lowest-value cards
        that are not trump and not point cards.
        '''
        hand = list(player.current_hand)

        # Separate trump and non-trump
        trumps = []
        non_trumps = []
        for c in hand:
            if is_trump(c, trump_suit, level_card_rank):
                trumps.append(c)
            else:
                non_trumps.append(c)

        # Sort non-trumps by rank (lowest rank = highest index in RANK_ORDER)
        def rank_key(c):
            return RANK_ORDER.get(c.rank, 99)

        non_trumps.sort(key=rank_key)

        # Prefer to bury low cards that aren't points
        point_cards = []
        non_point_cards = []
        for c in non_trumps:
            if c.rank in ('5', 'K') or c.rank == 'T':
                point_cards.append(c)
            else:
                non_point_cards.append(c)

        # Select 8 cards to bury: non-points first, then points
        to_bury = non_point_cards[-8:] if len(non_point_cards) >= 8 else non_point_cards[:]
        if len(to_bury) < 8:
            to_bury.extend(point_cards[:8 - len(to_bury)])

        # Remove from hand, add bottom
        for c in to_bury[:8]:
            player.remove_cards([c])

        return to_bury[:8]


def _cards_are_trump(cards, trump_suit, level_card_rank):
    ''' Check if ALL cards in the list are trump. '''
    return all(is_trump(c, trump_suit, level_card_rank) for c in cards)
