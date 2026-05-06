''' Tractor Environment
'''
from collections import OrderedDict
import numpy as np

from rlcard.envs import Env
from rlcard.games.tractor.utils import (
    CARD_TYPE_INDEX, CARD_TYPES, cards_to_onehot,
    cards2str,
)

DEFAULT_GAME_CONFIG = {
    'game_num_players': 4,
    'game_level_card': '2',
}


class TractorEnv(Env):
    ''' Tractor (拖拉机/升级/80分) RL environment.

    Wraps the TractorGame engine with state extraction, action encoding,
    and payoff calculation for RL training.
    '''

    def __init__(self, config):
        from rlcard.games.tractor import Game
        self.name = 'tractor'
        self.default_game_config = DEFAULT_GAME_CONFIG
        self.game = Game()
        super().__init__(config)

        # State shape: [hand(54) + others_hand(54) + trump_info(5) +
        #               num_cards_left(4) + stage(4) + bid_info(1) + scores(2)]
        # = 124 features
        self.state_shape = [[124] for _ in range(self.num_players)]
        self.action_shape = [[54] for _ in range(self.num_players)]

        # Build action index map dynamically
        self._build_action_map()

    def _build_action_map(self):
        ''' Build mapping from action string to ID and back.

        Since tractor has a dynamic action space, we pre-define
        common actions and assign IDs dynamically for legal actions.
        '''
        # Pre-build common single-card actions
        self._action_to_id = {}
        self._id_to_action = []

        # All singles (54 types)
        for ct in CARD_TYPES:
            self._action_to_id[ct] = len(self._id_to_action)
            self._id_to_action.append(ct)

        # All pairs (for each card type, the pair)
        for ct in CARD_TYPES:
            pair_str = ct + ct
            self._action_to_id[pair_str] = len(self._id_to_action)
            self._id_to_action.append(pair_str)

        # Special actions
        special_actions = ['pass', 'bury_done']
        for score in [80, 85, 90, 95, 100]:
            for suit in ['S', 'H', 'D', 'C', 'NT']:
                special_actions.append(f'bid_{score}_{suit}')
        for action in special_actions:
            if action not in self._action_to_id:
                self._action_to_id[action] = len(self._id_to_action)
                self._id_to_action.append(action)

    def _extract_state(self, state):
        ''' Extract feature vectors from game state dict.

        Args:
            state (dict): Raw game state

        Returns:
            OrderedDict: Extracted state with 'obs', 'legal_actions', etc.
        '''
        # Encode current hand
        current_hand = cards_to_onehot(state.get('current_hand', ''))

        # Encode others' hands (merged)
        others_hand = cards_to_onehot(state.get('others_hand', ''))

        # Trump info: one-hot for trump suit + one-hot for level card
        trump_suit = state.get('trump_suit', 'S')
        suit_onehot = np.zeros(4, dtype=np.int8)
        suit_map = {'S': 0, 'H': 1, 'D': 2, 'C': 3}
        suit_onehot[suit_map.get(trump_suit, 0)] = 1

        level_card = state.get('level_card', '2')
        level_onehot = np.zeros(1, dtype=np.int8)
        # Just encode the level as a scalar (normalized)
        rank_map = {'A': 14, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7,
                    '8': 8, '9': 9, 'T': 10, 'J': 11, 'Q': 12, 'K': 13}
        level_val = rank_map.get(level_card, 2) / 15.0
        level_arr = np.array([level_val], dtype=np.float32)

        # Num cards left
        num_left = state.get('num_cards_left', [25, 25, 25, 25])
        num_left_arr = np.array(num_left, dtype=np.int8) / 25.0

        # Stage one-hot
        stage = state.get('stage', 'PLAYING')
        stage_map = {'BIDDING': 0, 'BURYING': 1, 'PLAYING': 2, 'OVER': 3}
        stage_onehot = np.zeros(4, dtype=np.int8)
        stage_onehot[stage_map.get(stage, 0)] = 1

        # Bid score (normalized)
        bid_score = state.get('bid_score', 80)
        bid_arr = np.array([(bid_score - 80) / 25.0], dtype=np.float32)

        # Scores
        scores = state.get('scores', [0, 0])
        scores_arr = np.array(scores, dtype=np.float32) / 200.0

        # Dealer info
        dealer_id = state.get('dealer', 0) if state.get('dealer') is not None else 0

        # Combine all features
        obs = np.concatenate([
            current_hand.astype(np.float32),
            others_hand.astype(np.float32),
            suit_onehot.astype(np.float32),
            level_arr,
            num_left_arr.astype(np.float32),
            stage_onehot.astype(np.float32),
            bid_arr,
            scores_arr,
        ])

        legal_actions = self._get_legal_actions()
        extracted_state = OrderedDict({
            'obs': obs,
            'legal_actions': legal_actions,
        })
        extracted_state['raw_obs'] = state
        extracted_state['raw_legal_actions'] = [a for a in state.get('actions', [])]
        extracted_state['action_record'] = self.action_recorder
        return extracted_state

    def _decode_action(self, action_id):
        ''' Map action ID to action string.

        Args:
            action_id (int): Action ID

        Returns:
            str: Action string for the game engine
        '''
        if action_id < len(self._id_to_action):
            return self._id_to_action[action_id]
        return 'pass'

    def _get_legal_actions(self):
        ''' Get legal actions for current state.

        Returns:
            OrderedDict: {action_id: action_encoding}
        '''
        raw_actions = self.game.state.get('actions', [])
        legal_actions = OrderedDict()

        for action_str in raw_actions:
            if action_str in self._action_to_id:
                aid = self._action_to_id[action_str]
            else:
                # Dynamic action: assign a new ID
                aid = len(self._id_to_action)
                self._action_to_id[action_str] = aid
                self._id_to_action.append(action_str)

            # Encode action as multi-hot over card types
            from rlcard.games.tractor.utils import cards_to_onehot
            action_enc = cards_to_onehot(action_str)
            legal_actions[aid] = action_enc

        return legal_actions

    def get_payoffs(self):
        ''' Calculate payoffs for each player.

        Returns:
            np.array: Payoffs for each player [p0, p1, p2, p3]
        '''
        if self.game.game_result is None:
            return np.zeros(self.num_players)

        winner, levels = self.game.game_result

        # Determine payoffs based on each player's role
        payoffs = np.zeros(self.num_players)
        for i in range(self.num_players):
            if self.game.players[i].role == 'dealer':
                payoffs[i] = levels if winner == 'declarer' else -levels
            else:
                payoffs[i] = -levels if winner == 'declarer' else levels

        return payoffs

    def get_perfect_information(self):
        ''' Get perfect information about the current state. '''
        state = {}
        state['hand_cards'] = [
            cards2str(p.current_hand) for p in self.game.players
        ]
        state['trace'] = self.game.state.get('trace', [])
        state['current_player'] = self.game.round.current_player
        state['legal_actions'] = self.game.state.get('actions', [])
        state['trump_suit'] = self.game.round.trump_suit
        state['level_card'] = self.game.round.level_card_rank
        state['bid_score'] = self.game.round.bid_score
        state['dealer'] = self.game.round.dealer_id
        state['stage'] = self.game.round.stage
        return state

    def get_action_feature(self, action):
        ''' Get feature representation of an action. '''
        from rlcard.games.tractor.utils import cards_to_onehot
        action_str = self._decode_action(action)
        return cards_to_onehot(action_str)
