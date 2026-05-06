''' Tractor Dealer class
'''
import functools

from rlcard.games.tractor.utils import (
    init_108_deck, sort_cards, cards2str,
)


class TractorDealer:
    ''' Dealer handles deck creation, shuffling, and dealing.

    Tractor uses 2 decks = 108 cards. Each player gets 25 cards,
    and 8 cards become the bottom (kitty).
    '''

    def __init__(self, np_random):
        self.np_random = np_random
        self.deck = init_108_deck()
        self.bottom_cards = []

    def shuffle(self):
        ''' Shuffle the deck. '''
        self.np_random.shuffle(self.deck)

    def deal_cards(self, players, level_card_rank='2', trump_suit='S'):
        ''' Deal 25 cards to each player and set aside 8 bottom cards.

        Args:
            players (list): List of TractorPlayer objects
            level_card_rank (str): Current level card rank
            trump_suit (str): Trump suit (needed for sorting)
        '''
        self.shuffle()
        cards_per_player = 25
        for i, player in enumerate(players):
            start = i * cards_per_player
            end = start + cards_per_player
            hand = self.deck[start:end]
            player.set_current_hand(hand)
            player.sort_hand(trump_suit, level_card_rank)

        # Remaining 8 cards are bottom cards
        self.bottom_cards = self.deck[100:108]
