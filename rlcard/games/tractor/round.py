''' Tractor Round class
'''
import functools

from rlcard.games.tractor.utils import (
    str2cards, cards2str, sort_cards, get_lead_suit, count_points,
    get_pattern_type, SINGLE, PAIR, TRACTOR, THROW,
)
from rlcard.games.tractor import Dealer
from rlcard.games.tractor import Judger


class TractorRound:
    ''' Round manages the full game flow: BIDDING -> BURYING -> PLAYING -> OVER.

    In tractor, one "round" is a complete game from deal to final scoring.
    '''

    def __init__(self, np_random):
        self.np_random = np_random
        self.dealer_obj = Dealer(np_random)
        self.judger = Judger(np_random)
        self.trace = []

        # Game phase
        self.stage = 'BIDDING'

        # Player tracking
        self.current_player = 0
        self.num_players = 4
        self.players = None

        # Bidding
        self.dealer_id = None
        self.bid_score = 80
        self.trump_suit = 'S'
        self.level_card_rank = '2'
        self.bid_actions_count = 0
        self.consecutive_passes = 0
        self.highest_bid = None
        self.redeal_count = 0

        # Playing
        self.trick_leader = 0
        self.trick_count = 0
        self.trick_players_played = 0
        self.trick_cards = [None, None, None, None]
        self.trick_suits = [None, None, None, None]

        # Bottom cards reference
        self.bottom_cards = []

        # Public state
        self.public = {}

    def init(self, players):
        ''' Initialize the round: deal cards and start bidding. '''
        self.players = players
        self._init_public()
        self._deal_and_start_bidding(players)

    def _init_public(self):
        ''' Initialize public game state. '''
        self.public = {
            'trace': [],
            'played_cards': ['', '', '', ''],
            'dealer': self.dealer_id,
            'trump_suit': self.trump_suit,
            'level_card': self.level_card_rank,
            'bid_score': self.bid_score,
            'stage': self.stage,
            'scores': [0, 0],  # [declarer_collected, opponent_collected]
            'trick_cards': [None, None, None, None],
            'trick_suits': [None, None, None, None],
            'current_player': self.current_player,
        }

    def _deal_and_start_bidding(self, players):
        ''' Shuffle, deal, and start bidding phase. '''
        self.dealer_obj.deal_cards(players, self.level_card_rank, self.trump_suit)
        self.bottom_cards = list(self.dealer_obj.bottom_cards)
        self.stage = 'BIDDING'
        self.current_player = 0
        self.bid_actions_count = 0
        self.consecutive_passes = 0
        self.highest_bid = None
        self.dealer_id = None
        self.bid_score = 80
        self.public['stage'] = 'BIDDING'
        self.public['dealer'] = None
        self.public['trump_suit'] = self.trump_suit
        self.public['bid_score'] = self.bid_score

    def proceed_round(self, player, action):
        ''' Process an action and advance the game state.

        Returns:
            int or None: The trick winner if a trick just completed, else None
        '''
        pid = player.player_id
        self.trace.append((pid, action))
        self.public['trace'].append((pid, action))

        if self.stage == 'BIDDING':
            return self._process_bidding(player, action)
        elif self.stage == 'BURYING':
            return self._process_burying(player, action)
        elif self.stage == 'PLAYING':
            return self._process_playing(player, action)
        return None

    # ------------------------------------------------------------------
    # Bidding phase
    # ------------------------------------------------------------------

    def _process_bidding(self, player, action):
        ''' Process a bidding action with competitive multi-player bidding.

        Each player in turn can bid a higher score (80->85->90->95->100)
        with a trump suit (S, H, D, C, NT) or pass.
        Two consecutive passes after a bid end the bidding.
        If all players pass without a bid, the hand is redealt.
        '''
        if action == 'pass':
            self.consecutive_passes += 1
        elif action.startswith('bid_'):
            parts = action.split('_')
            score = int(parts[1])
            suit = parts[2]

            if self.highest_bid is None or score > self.highest_bid:
                self.dealer_id = player.player_id
                self.highest_bid = score
                self.bid_score = score
                self.trump_suit = suit
                self.public['dealer'] = self.dealer_id
                self.public['trump_suit'] = self.trump_suit
                self.public['bid_score'] = self.bid_score
                player.role = 'dealer'
                # Set partnerships based on who won the bid
                partner_id = (player.player_id + 2) % 4
                self.players[partner_id].role = 'dealer'
                for i in range(4):
                    if i != player.player_id and i != partner_id:
                        self.players[i].role = 'opponent'
                self.consecutive_passes = 0
            else:
                # Bid too low - treat as pass
                self.consecutive_passes += 1
        else:
            self.consecutive_passes += 1

        self.bid_actions_count += 1

        # Two consecutive passes after a valid bid -> end bidding
        if self.consecutive_passes >= 2 and self.dealer_id is not None:
            self._start_burying()
            self.current_player = self.dealer_id
            self.public['current_player'] = self.current_player
            return None

        # All passed, no bid -> redeal (max 3 redeals to prevent loops)
        if self.bid_actions_count >= 4 and self.dealer_id is None:
            self.redeal_count += 1
            if self.redeal_count > 3:
                # Force player 0 to bid 80 with default trump
                self.dealer_id = 0
                self.highest_bid = 80
                self.bid_score = 80
                self.trump_suit = 'S'
                self.public['dealer'] = 0
                self.public['trump_suit'] = 'S'
                self.public['bid_score'] = 80
                # Set partnerships: player 0 is dealer, partner is 2
                self.players[0].role = 'dealer'
                self.players[2].role = 'dealer'
                self.players[1].role = 'opponent'
                self.players[3].role = 'opponent'
                self._start_burying()
                self.current_player = self.dealer_id
                self.public['current_player'] = self.current_player
            else:
                self._deal_and_start_bidding(self.players)
            return None

        # Next player: counter-clockwise
        self.current_player = (self.current_player - 1) % self.num_players
        self.public['current_player'] = self.current_player
        return None

    def _start_burying(self):
        ''' Transition to burying phase. '''
        self.stage = 'BURYING'
        self.public['stage'] = 'BURYING'

    # ------------------------------------------------------------------
    # Burying phase
    # ------------------------------------------------------------------

    def _process_burying(self, player, action):
        ''' Process burying action. Auto-bury 8 cards. '''
        bottom_cards = self.bottom_cards

        # Add bottom cards to dealer's hand
        player.add_cards(bottom_cards)
        player.sort_hand(self.trump_suit, self.level_card_rank)

        # Auto-bury 8 cards (the actual cards buried are returned)
        buried = self.judger.auto_bury(player, bottom_cards,
                                       self.trump_suit, self.level_card_rank)
        player.sort_hand(self.trump_suit, self.level_card_rank)

        # Store buried cards for end-game scoring
        self.bottom_cards = buried

        # Transition to playing phase
        self._start_playing()
        return None

    def _start_playing(self):
        ''' Transition to playing phase. '''
        self.stage = 'PLAYING'
        self.public['stage'] = 'PLAYING'
        self.trick_count = 0
        self.trick_leader = self.dealer_id
        self.current_player = self.dealer_id
        self.public['current_player'] = self.current_player
        self._reset_trick_state()

    def _reset_trick_state(self):
        ''' Reset state for a new trick. '''
        self.trick_players_played = 0
        self.trick_cards = [None, None, None, None]
        self.trick_suits = [None, None, None, None]
        self.public['trick_cards'] = [None, None, None, None]
        self.public['trick_suits'] = [None, None, None, None]

    # ------------------------------------------------------------------
    # Playing phase
    # ------------------------------------------------------------------

    def _process_playing(self, player, action):
        ''' Process a playing action. '''
        pid = player.player_id

        # Record the play
        self.trick_cards[pid] = action
        lead_suit = get_lead_suit(action, self.trump_suit, self.level_card_rank)
        self.trick_suits[pid] = lead_suit
        self.public['trick_cards'][pid] = action
        self.public['trick_suits'][pid] = lead_suit
        self.trick_players_played += 1

        # Remove played cards from hand
        played = str2cards(action)
        player.remove_cards(played)

        # Check if trick is complete
        if self.trick_players_played == 4:
            # Determine winner
            winner = self.judger.judge_trick(
                self.trick_cards, self.trick_suits,
                self.trump_suit, self.level_card_rank
            )

            # Count points for opponent side (based on role, not hardcoded index)
            for i, tc in enumerate(self.trick_cards):
                if tc:
                    trick_cards_list = str2cards(tc)
                    points = count_points(trick_cards_list)
                    if self.players[i].role == 'opponent':
                        self.public['scores'][1] += points

            # Prepare for next trick
            self.trick_count += 1

            if len(player.current_hand) == 0:
                # Game over - last trick winner gets bottom cards
                # If winner is opponent, bottom card points are doubled
                if self.players[winner].role == 'opponent':
                    bottom_points = count_points(self.bottom_cards)
                    self.public['scores'][1] += bottom_points * 2
                self.stage = 'OVER'
                self.public['stage'] = 'OVER'
                self.current_player = -1  # No more players
                self.public['current_player'] = self.current_player
            else:
                self.trick_leader = winner
                self.current_player = winner
                self.public['current_player'] = self.current_player
                self._reset_trick_state()

            return winner
        else:
            # Move to next player: counter-clockwise
            self.current_player = (self.current_player - 1) % self.num_players
            self.public['current_player'] = self.current_player
            return None

    def step_back(self, players):
        ''' Reverse the last action. '''
        if not self.trace:
            return None, None

        player_id, action = self.trace.pop()
        if self.public['trace']:
            self.public['trace'].pop()

        # Restore cards
        if (action and action not in ('pass', 'bid_80_S', 'bury_done')
                and not action.startswith('bid_')):
            cards = str2cards(action)
            players[player_id].add_cards(cards)
            players[player_id].sort_hand(self.trump_suit, self.level_card_rank)

        # Restore game state
        if self.stage == 'PLAYING':
            if self.trick_players_played == 0:
                # We're at start of a trick, go back to previous trick
                if self.trick_count > 0:
                    self.trick_count -= 1
                    # Find previous trick winner from trace
                    # For simplicity, just reset to trick start
                    self.trick_players_played = 0
                    self.trick_cards = [None, None, None, None]
                    self.trick_suits = [None, None, None, None]
            else:
                self.trick_players_played -= 1
                self.trick_cards[player_id] = None
                self.trick_suits[player_id] = None
            self.current_player = player_id
        elif self.stage == 'BURYING':
            self.stage = 'BIDDING'
            self.public['stage'] = 'BIDDING'
            self.current_player = player_id
            self.bid_actions_count = max(0, self.bid_actions_count - 1)
        elif self.stage == 'BIDDING':
            self.current_player = player_id
            self.bid_actions_count = max(0, self.bid_actions_count - 1)
            self.consecutive_passes = max(0, self.consecutive_passes - 1)
            # Reset dealer if their bid was undone
            if self.dealer_id == player_id and self.public.get('dealer') == player_id:
                # Undo bid - revert to no dealer for simplicity
                # (full restore would need tracking all prior state)
                pass

        return player_id, action
