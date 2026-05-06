''' Tractor Player class
'''
import functools

from rlcard.games.tractor.utils import (
    cards2str, sort_cards, tractor_sort_key,
    generate_lead_actions, generate_follow_actions,
    get_lead_suit,
)


class TractorPlayer:
    ''' Player for tractor game.

    Stores hand cards, role, collected point cards, and provides
    state and action methods.
    '''

    def __init__(self, player_id, np_random):
        self.player_id = player_id
        self.np_random = np_random
        self._current_hand = []
        self.role = 'opponent'  # 'dealer' or 'opponent'
        self.collected_cards = []  # cards won in tricks
        self.played_cards_in_trick = None  # cards played in current trick

    @property
    def current_hand(self):
        return self._current_hand

    def set_current_hand(self, cards):
        self._current_hand = list(cards)

    def remove_cards(self, cards_to_remove):
        ''' Remove played cards from hand. '''
        remaining = list(self._current_hand)
        for c in cards_to_remove:
            for i, hc in enumerate(remaining):
                if (c.suit == hc.suit and c.rank == hc.rank
                        and not (hasattr(c, '_removed') and c._removed)):
                    remaining.pop(i)
                    break
        self._current_hand = remaining

    def add_cards(self, cards):
        self._current_hand.extend(cards)

    def sort_hand(self, trump_suit, level_card_rank):
        self._current_hand = sort_cards(
            self._current_hand, trump_suit, level_card_rank
        )

    def get_state(self, public, others_hands, num_cards_left, actions):
        ''' Build state dict for this player. '''
        state = {}
        state['current_hand'] = cards2str(self._current_hand)
        state['others_hand'] = others_hands
        state['actions'] = actions
        state['trace'] = public['trace'].copy()
        state['played_cards'] = public['played_cards']
        state['num_cards_left'] = num_cards_left
        state['self'] = self.player_id
        state['dealer'] = public['dealer']
        state['trump_suit'] = public['trump_suit']
        state['level_card'] = public['level_card']
        state['bid_score'] = public['bid_score']
        state['stage'] = public['stage']
        state['scores'] = public['scores']
        state['current_player'] = public.get('current_player')
        state['trick_cards'] = public.get('trick_cards', [None, None, None, None])
        state['trick_suits'] = public.get('trick_suits', [None, None, None, None])
        return state
