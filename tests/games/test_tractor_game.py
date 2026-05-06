import unittest
import numpy as np
from rlcard.games.tractor.game import TractorGame as Game
from rlcard.games.tractor.player import TractorPlayer as Player
from rlcard.games.tractor.dealer import TractorDealer
from rlcard.games.tractor.judger import TractorJudger
from rlcard.games.tractor.utils import (
    init_108_deck, card_str, cards2str, str2cards, str2card,
    is_trump, is_joker, is_level_card, is_permanent_trump,
    get_trump_rank, get_side_suit_rank, get_card_suit,
    get_pattern_type, is_same_card, decompose_cards,
    generate_lead_actions, generate_follow_actions,
    get_lead_suit, count_points, count_card_points,
    calculate_upgrade, sort_cards,
    SINGLE, PAIR, TRACTOR, THROW,
)
from rlcard.games.base import Card


class TestTractorGame(unittest.TestCase):
    def test_get_num_players(self):
        game = Game()
        self.assertEqual(game.get_num_players(), 4)

    def test_get_num_actions(self):
        game = Game()
        self.assertGreaterEqual(game.get_num_actions(), 50)

    def test_init_game(self):
        game = Game()
        state, player_id = game.init_game()
        self.assertIsInstance(state, dict)
        self.assertIn('current_hand', state)
        self.assertIn('actions', state)
        self.assertIsInstance(player_id, int)
        self.assertGreaterEqual(player_id, -1)

    def test_get_player_id(self):
        game = Game()
        _, init_player = game.init_game()
        current = game.get_player_id()
        self.assertEqual(init_player, current)

    def test_is_over_after_init(self):
        game = Game()
        game.init_game()
        self.assertFalse(game.is_over())

    def test_step(self):
        game = Game()
        game.init_game()
        actions = game.get_state(game.get_player_id())['actions']
        if actions:
            state, next_id = game.step(actions[0])
            self.assertIsInstance(state, dict)
            self.assertIsInstance(next_id, int)

    def test_get_payoffs(self):
        # Tractor doesn't need get_payoffs on Game, skip
        pass


class TestTractorDealer(unittest.TestCase):
    def test_init_deck(self):
        dealer = TractorDealer(np.random.RandomState())
        self.assertEqual(len(dealer.deck), 108)

    def test_deal_cards(self):
        np_random = np.random.RandomState()
        dealer = TractorDealer(np_random)
        players = [Player(i, np_random) for i in range(4)]
        dealer.deal_cards(players)
        for p in players:
            self.assertEqual(len(p.current_hand), 25)
        self.assertEqual(len(dealer.bottom_cards), 8)

    def test_deck_has_two_jokers(self):
        deck = init_108_deck()
        bj_count = sum(1 for c in deck if c.suit == 'BJ')
        rj_count = sum(1 for c in deck if c.suit == 'RJ')
        self.assertEqual(bj_count, 2)
        self.assertEqual(rj_count, 2)


class TestTractorPlayer(unittest.TestCase):
    def test_player_init(self):
        player = Player(0, np.random.RandomState())
        self.assertEqual(player.player_id, 0)
        self.assertEqual(len(player.current_hand), 0)
        self.assertEqual(player.role, 'opponent')

    def test_set_and_get_hand(self):
        player = Player(0, np.random.RandomState())
        cards = [Card('S', 'A'), Card('H', 'K')]
        player.set_current_hand(cards)
        self.assertEqual(len(player.current_hand), 2)

    def test_remove_cards(self):
        player = Player(0, np.random.RandomState())
        cards = [Card('S', 'A'), Card('S', '2'), Card('H', 'K')]
        player.set_current_hand(cards)
        player.remove_cards([Card('S', 'A')])
        self.assertEqual(len(player.current_hand), 2)

    def test_sort_hand_no_crash(self):
        player = Player(0, np.random.RandomState())
        cards = [Card('S', 'A'), Card('H', 'K'), Card('D', '2'), Card('C', 'T')]
        player.set_current_hand(cards)
        player.sort_hand('S', '2')


class TestTractorUtils(unittest.TestCase):
    def test_init_108_deck(self):
        deck = init_108_deck()
        self.assertEqual(len(deck), 108)

    def test_card_str_roundtrip(self):
        c = Card('S', 'A')
        self.assertEqual(card_str(c), 'AS')
        self.assertEqual(str2card('AS').suit, 'S')
        self.assertEqual(str2card('AS').rank, 'A')

    def test_cards2str_str2cards_roundtrip(self):
        cards = [Card('S', 'A'), Card('H', 'K')]
        s = cards2str(cards)
        restored = str2cards(s)
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored[0].suit, cards[0].suit)
        self.assertEqual(restored[0].rank, cards[0].rank)

    def test_is_trump_basic(self):
        self.assertTrue(is_joker(Card('BJ', '')))
        self.assertTrue(is_joker(Card('RJ', '')))
        self.assertFalse(is_joker(Card('S', 'A')))

    def test_is_trump_with_trump_suit(self):
        self.assertTrue(is_trump(Card('S', 'A'), 'S', '2'))
        self.assertFalse(is_trump(Card('H', 'A'), 'S', '2'))
        self.assertTrue(is_trump(Card('BJ', ''), 'S', '2'))

    def test_is_level_card(self):
        self.assertTrue(is_level_card(Card('S', '2'), '2'))
        self.assertFalse(is_level_card(Card('S', 'A'), '2'))

    def test_get_pattern_type_single(self):
        cards = [Card('S', 'A')]
        self.assertEqual(get_pattern_type(cards), SINGLE)

    def test_get_pattern_type_pair(self):
        # Need two cards with same suit and rank
        cards = [Card('S', 'A'), Card('S', 'A')]
        self.assertEqual(get_pattern_type(cards), PAIR)

    def test_get_pattern_type_throw(self):
        cards = [Card('S', 'A'), Card('H', 'K')]
        self.assertEqual(get_pattern_type(cards), THROW)

    def test_get_pattern_type_single_no_trump(self):
        cards = [Card('S', 'A')]
        self.assertEqual(get_pattern_type(cards, 'H', '2'), SINGLE)

    def test_is_same_card(self):
        self.assertTrue(is_same_card(Card('S', 'A'), Card('S', 'A')))
        self.assertFalse(is_same_card(Card('S', 'A'), Card('S', 'K')))

    def test_count_card_points(self):
        self.assertEqual(count_card_points(Card('S', 'K')), 10)
        self.assertEqual(count_card_points(Card('H', 'T')), 10)
        self.assertEqual(count_card_points(Card('D', '5')), 5)
        self.assertEqual(count_card_points(Card('C', '3')), 0)

    def test_count_points(self):
        cards = [Card('S', 'K'), Card('H', 'T'), Card('D', '5'), Card('C', 'A')]
        self.assertEqual(count_points(cards), 25)

    def test_calculate_upgrade_declarer_win(self):
        winner, levels = calculate_upgrade(80, 30)
        self.assertEqual(winner, 'declarer')
        self.assertGreaterEqual(levels, 1)

    def test_calculate_upgrade_opponent_win(self):
        winner, levels = calculate_upgrade(80, 120)
        self.assertEqual(winner, 'opponent')
        self.assertGreaterEqual(levels, 1)

    def test_generate_lead_actions(self):
        hand = [Card('S', 'A'), Card('S', 'K'), Card('H', '2'), Card('H', '2'),
                Card('D', 'Q'), Card('C', 'T')]
        actions = generate_lead_actions(hand)
        self.assertGreater(len(actions), 0)
        for a in actions:
            self.assertIsInstance(a, str)

    def test_generate_follow_actions_single(self):
        hand = [Card('S', 'K'), Card('S', 'Q'), Card('H', 'A')]
        actions = generate_follow_actions(hand, 'SA', 'S', 'S', '2')
        self.assertGreater(len(actions), 0)

    def test_generate_follow_actions_no_suit(self):
        hand = [Card('H', 'A'), Card('H', 'K')]
        actions = generate_follow_actions(hand, 'SA', 'S', 'S', '2')
        self.assertGreater(len(actions), 0)

    def test_get_lead_suit_trump(self):
        suit = get_lead_suit('BJ', 'S', '2')
        self.assertEqual(suit, 'TRUMP')

    def test_sort_cards_no_crash(self):
        cards = [Card('S', 'A'), Card('BJ', ''), Card('H', 'K'), Card('S', '2')]
        sorted_cards = sort_cards(cards, 'S', '2')
        self.assertEqual(len(sorted_cards), 4)


class TestTractorJudger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np_random = np.random.RandomState()

    def test_legal_actions_bidding(self):
        from rlcard.games.tractor.utils import generate_lead_actions
        judger = TractorJudger(self.np_random)
        public = {'stage': 'BIDDING', 'dealer': None, 'bid_score': 80,
                  'trump_suit': 'S', 'level_card': '2'}
        player = Player(0, self.np_random)
        actions = judger.get_legal_actions(player, public)
        self.assertIn('pass', actions)
        bids = [a for a in actions if a.startswith('bid_')]
        self.assertGreater(len(bids), 0)

    def test_legal_actions_playing_as_leader(self):
        judger = TractorJudger(self.np_random)
        public = {
            'stage': 'PLAYING', 'trump_suit': 'S', 'level_card': '2',
            'trick_cards': [None, None, None, None],
            'trick_suits': [None, None, None, None],
            'dealer': 0, 'bid_score': 80, 'trace': [],
            'played_cards': ['', '', '', ''], 'scores': [0, 0],
        }
        player = Player(0, self.np_random)
        cards = [Card('S', 'A'), Card('S', 'K'), Card('H', '2'), Card('H', '2'),
                 Card('D', 'Q'), Card('C', 'T')]
        player.set_current_hand(cards)
        actions = judger.get_legal_actions(player, public)
        self.assertGreater(len(actions), 0)

    def test_judge_trick_trump_beats_non(self):
        judger = TractorJudger(self.np_random)
        # trump card (SA with trump_suit=S) beats non-trump, non-level card (H3)
        trick_cards = ['SA', 'H3', None, None]
        trick_suits = ['TRUMP', 'H', None, None]
        winner = judger.judge_trick(trick_cards, trick_suits, 'S', '2')
        self.assertEqual(winner, 0)  # trump beats non-trump

    def test_auto_bury(self):
        judger = TractorJudger(self.np_random)
        player = Player(0, self.np_random)
        cards = init_108_deck()[:33]  # 33 cards including 8 bottom
        player.set_current_hand(cards)
        bottom = init_108_deck()[100:108]
        buried = judger.auto_bury(player, bottom, 'S', '2')
        self.assertGreaterEqual(len(buried), 1)

    def test_bidding_actions_competitive(self):
        judger = TractorJudger(self.np_random)
        public = {'stage': 'BIDDING', 'dealer': 0, 'bid_score': 90,
                  'trump_suit': 'H', 'level_card': '2'}
        player = Player(1, self.np_random)
        actions = judger.get_legal_actions(player, public)
        self.assertIn('pass', actions)


if __name__ == '__main__':
    unittest.main()
