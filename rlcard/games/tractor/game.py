''' Tractor Game class
'''
import functools
import numpy as np

from rlcard.games.tractor.utils import (
    cards2str, sort_cards,
)
from rlcard.games.tractor import Player
from rlcard.games.tractor import Round
from rlcard.games.tractor import Judger


class TractorGame:
    ''' Game engine for Tractor (拖拉机/升级/80分).

    Provides standard rlcard game interface: init_game, step, get_state,
    is_over, get_num_players, get_num_actions, get_player_id.
    '''

    def __init__(self, allow_step_back=False):
        self.allow_step_back = allow_step_back
        self.np_random = np.random.RandomState()
        self.num_players = 4

    def init_game(self):
        ''' Initialize a new game.

        Returns:
            tuple: (state_dict, current_player_id)
        '''
        self.history = []
        self.winner_id = None
        self.game_result = None  # ('declarer', levels) or ('opponent', levels)

        # Create players
        self.players = [
            Player(i, self.np_random) for i in range(self.num_players)
        ]

        # Create round (handles deal, bidding, burying, playing)
        self.round = Round(self.np_random)
        self.round.init(self.players)

        # Create judger
        self.judger = self.round.judger

        # Get initial state
        player_id = self.round.current_player
        self.state = self.get_state(player_id)

        return self.state, player_id

    def step(self, action):
        ''' Execute an action and advance the game.

        Args:
            action (str): Action string

        Returns:
            tuple: (next_state_dict, next_player_id)
        '''
        player = self.players[self.round.current_player]
        self.round.proceed_round(player, action)

        next_id = self.round.current_player

        if self.round.stage == 'OVER':
            self.winner_id = self._determine_winner()
            self.game_result = self._calculate_result()

        state = self.get_state(next_id)
        self.state = state

        return state, next_id

    def _determine_winner(self):
        ''' Determine which side won based on scores. '''
        opponent_score = self.round.public['scores'][1]
        bid_score = self.round.bid_score
        if opponent_score < bid_score:
            return 0  # declarer side wins (represented by player 0)
        else:
            return 1  # opponent side wins (represented by player 1)

    def _calculate_result(self):
        ''' Calculate the game result: (winner_side, levels_up). '''
        opponent_score = self.round.public['scores'][1]
        bid_score = self.round.bid_score
        from rlcard.games.tractor.utils import calculate_upgrade
        return calculate_upgrade(bid_score, opponent_score)

    def step_back(self):
        ''' Step back to previous state.

        Returns:
            bool: True if successful
        '''
        if not self.round.trace:
            return False

        self.winner_id = None
        self.game_result = None

        player_id, cards = self.round.step_back(self.players)

        if self.round.stage == 'OVER':
            self.round.stage = 'PLAYING'
            self.round.public['stage'] = 'PLAYING'

        self.state = self.get_state(self.round.current_player)
        return True

    def get_state(self, player_id):
        ''' Get the state for a specific player.

        Args:
            player_id (int): Player ID

        Returns:
            dict: State dictionary
        '''
        if player_id == -1:
            # Game is over, return state for last active player
            player_id = 0

        player = self.players[player_id]
        others_hands = self._get_others_hands(player)
        num_cards_left = [len(self.players[i].current_hand)
                          for i in range(self.num_players)]

        if self.is_over():
            actions = []
        else:
            self.round.public['other_hands'] = [
                cards2str(p.current_hand)
                for p in self.players
                if p.player_id != player_id and p.role != player.role
            ]
            actions = self.judger.get_legal_actions(player, self.round.public)

        state = player.get_state(self.round.public, others_hands,
                                 num_cards_left, actions)
        return state

    @staticmethod
    def get_num_actions():
        ''' Return the maximum number of possible actions.

        For tractor, the action space is dynamic. We return a reasonable
        upper bound for encoding purposes.
        '''
        return 10000  # large upper bound for dynamic action space

    def get_player_id(self):
        ''' Return current player's ID. '''
        return self.round.current_player

    def get_num_players(self):
        ''' Return number of players. '''
        return self.num_players

    def is_over(self):
        ''' Check if the game is over. '''
        return self.round.stage == 'OVER'

    def _get_others_hands(self, player):
        ''' Get merged string of other players' hands. '''
        others = []
        for p in self.players:
            if p.player_id != player.player_id:
                others.extend(p.current_hand)
        return cards2str(others)
