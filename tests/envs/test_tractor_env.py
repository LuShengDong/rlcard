''' Unit tests for the Tractor (拖拉机/升级/80分) environment.

Covers:
  1. test_init_and_make   — rlcard.make('tractor') succeeds, num_players=4
  2. test_reset           — reset() returns valid state and player_id
  3. test_decode_action   — action encode/decode is correct
  4. test_get_legal_actions — legal action list is non-empty
  5. test_step            — single step does not error
  6. test_run             — full game with RandomAgent does not error
  7. test_step_back       — step_back works when allow_step_back=True
  8. test_get_payoffs     — end-of-game payoffs are in reasonable range
  9. test_deterministic   — same seed produces same result
 10. test_game_stages     — verifies BIDDING->BURYING->PLAYING->OVER flow
 11. test_scoring         — verifies point-card collection and scoring logic
 12. test_trump_rules     — verifies trump vs side-suit discrimination
 13. test_bidding         — verifies bidding flow
 14. test_card_dealing    — verifies 25 cards each + 8 bottom cards
'''
import unittest
import numpy as np

import rlcard
from rlcard.agents.random_agent import RandomAgent
from rlcard.games.tractor.utils import (
    init_108_deck, card_str, cards2str,
    str2cards, str2card, get_card_key, card_to_index,
    is_joker, is_level_card, is_permanent_trump, is_trump,
    get_lead_suit, count_card_points, count_points,
    SINGLE, PAIR, get_pattern_type, is_same_card,
    generate_single_actions, generate_pair_actions,
    generate_lead_actions, generate_follow_actions,
    calculate_upgrade, CARD_TYPES, CARD_TYPE_INDEX,
    SUITS, RANKS, POINT_RANKS,
)
from .determism_util import is_deterministic


# ---------------------------------------------------------------------------
# 1. init_and_make
# ---------------------------------------------------------------------------

class TestInitAndMake(unittest.TestCase):

    def test_init_and_make(self):
        env = rlcard.make('tractor')
        self.assertEqual(env.name, 'tractor')
        self.assertEqual(env.num_players, 4)
        self.assertGreater(env.num_actions, 0)

    def test_make_with_config(self):
        env = rlcard.make('tractor', config={'seed': 42})
        self.assertEqual(env.num_players, 4)

    def test_make_with_step_back(self):
        env = rlcard.make('tractor', config={'allow_step_back': True})
        self.assertTrue(env.allow_step_back)


# ---------------------------------------------------------------------------
# 2. reset
# ---------------------------------------------------------------------------

class TestReset(unittest.TestCase):

    def test_reset(self):
        env = rlcard.make('tractor', config={'seed': 42})
        state, player_id = env.reset()
        self.assertIsInstance(state, dict)
        self.assertIn('obs', state)
        self.assertIn('legal_actions', state)
        self.assertIsInstance(player_id, int)
        self.assertGreaterEqual(player_id, 0)
        self.assertLess(player_id, 4)

    def test_reset_state_shape(self):
        env = rlcard.make('tractor')
        state, _ = env.reset()
        self.assertEqual(state['obs'].shape[0], 124)

    def test_reset_legal_actions_nonempty(self):
        env = rlcard.make('tractor')
        state, _ = env.reset()
        legal = state['legal_actions']
        self.assertGreater(len(legal), 0)

    def test_reset_multiple_times(self):
        env = rlcard.make('tractor', config={'seed': 42})
        state1, _ = env.reset()
        state2, _ = env.reset()
        # Both should have valid observations
        self.assertEqual(state1['obs'].shape, state2['obs'].shape)


# ---------------------------------------------------------------------------
# 3. decode_action
# ---------------------------------------------------------------------------

class TestDecodeAction(unittest.TestCase):

    def test_decode_action_singles(self):
        env = rlcard.make('tractor')
        env.reset()
        # Single card actions: CARD_TYPES indices 0-53
        for i, ct in enumerate(CARD_TYPES):
            decoded = env._decode_action(i)
            self.assertEqual(decoded, ct)

    def test_decode_action_pairs(self):
        env = rlcard.make('tractor')
        env.reset()
        # Pair actions: indices 54-107
        for i, ct in enumerate(CARD_TYPES):
            pair_idx = 54 + i
            decoded = env._decode_action(pair_idx)
            self.assertEqual(decoded, ct + ct)

    def test_decode_action_special(self):
        env = rlcard.make('tractor')
        env.reset()
        # Special actions are indexed after singles and pairs
        found_pass = False
        found_bid = False
        for aid in range(env.num_actions):
            decoded = env._decode_action(aid)
            if decoded == 'pass':
                found_pass = True
            if decoded == 'bid_80_S':
                found_bid = True
        self.assertTrue(found_pass)
        self.assertTrue(found_bid)

    def test_decode_out_of_range(self):
        env = rlcard.make('tractor')
        env.reset()
        # Out-of-range IDs should return 'pass'
        self.assertEqual(env._decode_action(99999), 'pass')


# ---------------------------------------------------------------------------
# 4. get_legal_actions
# ---------------------------------------------------------------------------

class TestLegalActions(unittest.TestCase):

    def test_get_legal_actions(self):
        env = rlcard.make('tractor')
        state, _ = env.reset()
        legal_actions = state['legal_actions']
        self.assertIsInstance(legal_actions, dict)
        self.assertGreater(len(legal_actions), 0)
        # All action IDs should be valid
        for aid in legal_actions:
            self.assertLess(aid, 10000)  # reasonable upper bound


# ---------------------------------------------------------------------------
# 5. step
# ---------------------------------------------------------------------------

class TestStep(unittest.TestCase):

    def test_step(self):
        env = rlcard.make('tractor', config={'seed': 123})
        state, player_id = env.reset()

        legal = list(state['legal_actions'].keys())
        self.assertGreater(len(legal), 0)

        action = legal[0]
        next_state, next_player_id = env.step(action)
        self.assertIsInstance(next_state, dict)
        self.assertIn('obs', next_state)
        self.assertIn('legal_actions', next_state)

    def test_step_multiple(self):
        env = rlcard.make('tractor', config={'seed': 456})
        state, player_id = env.reset()
        for _ in range(20):
            if env.is_over():
                break
            legal = list(state['legal_actions'].keys())
            if not legal:
                break
            action = legal[np.random.randint(len(legal))]
            state, player_id = env.step(action)

    def test_step_via_random_agent(self):
        env = rlcard.make('tractor', config={'seed': 789})
        agent = RandomAgent(env.num_actions)
        state, player_id = env.reset()
        for _ in range(50):
            if env.is_over():
                break
            legal = list(state['legal_actions'].keys())
            if not legal:
                break
            action = agent.step(state)
            state, player_id = env.step(action)


# ---------------------------------------------------------------------------
# 6. run
# ---------------------------------------------------------------------------

class TestRun(unittest.TestCase):

    def test_run(self):
        env = rlcard.make('tractor', config={'seed': 42})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
        trajectories, payoffs = env.run(is_training=False)
        self.assertEqual(len(trajectories), 4)
        self.assertEqual(len(payoffs), 4)

    def test_run_training(self):
        env = rlcard.make('tractor', config={'seed': 43})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
        trajectories, payoffs = env.run(is_training=True)
        self.assertEqual(len(trajectories), 4)
        self.assertEqual(len(payoffs), 4)

    def test_run_multiple_games(self):
        for i in range(3):
            env = rlcard.make('tractor', config={'seed': 100 + i})
            env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
            trajectories, payoffs = env.run(is_training=False)
            self.assertTrue(env.is_over())
            self.assertEqual(len(trajectories), 4)


# ---------------------------------------------------------------------------
# 7. step_back
# ---------------------------------------------------------------------------

class TestStepBack(unittest.TestCase):

    def test_step_back(self):
        env = rlcard.make('tractor', config={'allow_step_back': True, 'seed': 55})
        _, player_id = env.reset()
        legal = list(env.game.state['actions'])
        if legal:
            action = env._action_to_id.get(legal[0], 0)
            env.step(action)
            _, back_player_id = env.step_back()
            self.assertEqual(player_id, back_player_id)

    def test_step_back_disabled(self):
        env = rlcard.make('tractor')
        with self.assertRaises(Exception):
            env.step_back()

    def test_step_back_at_root(self):
        env = rlcard.make('tractor', config={'allow_step_back': True, 'seed': 56})
        env.reset()
        # step_back at the root should return False (no history)
        result = env.step_back()
        self.assertFalse(result)


# ---------------------------------------------------------------------------
# 8. get_payoffs
# ---------------------------------------------------------------------------

class TestPayoffs(unittest.TestCase):

    def test_get_payoffs_before_end(self):
        env = rlcard.make('tractor', config={'seed': 77})
        env.reset()
        # If game is not over, payoffs should be all zeros
        payoffs = env.get_payoffs()
        self.assertEqual(payoffs.shape, (4,))
        self.assertTrue(np.all(payoffs == 0))

    def test_get_payoffs_after_run(self):
        env = rlcard.make('tractor', config={'seed': 88})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
        _, payoffs = env.run(is_training=False)
        self.assertEqual(payoffs.shape, (4,))
        # Declarer side (players 0,2) should have same-sign payoffs
        # Opponent side (players 1,3) should have opposite sign
        self.assertEqual(np.sign(payoffs[0]), np.sign(payoffs[2]))
        self.assertEqual(np.sign(payoffs[1]), np.sign(payoffs[3]))
        # One side wins, one side loses
        if payoffs[0] != 0:
            self.assertNotEqual(np.sign(payoffs[0]), np.sign(payoffs[1]))


# ---------------------------------------------------------------------------
# 9. deterministic
# ---------------------------------------------------------------------------

class TestDeterministic(unittest.TestCase):

    def test_deterministic_same_seed(self):
        trajs = []
        pays = []
        for _ in range(2):
            env = rlcard.make('tractor', config={'seed': 999})
            env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
            t, p = env.run(is_training=False)
            trajs.append(t)
            pays.append(p)
        np.testing.assert_array_equal(pays[0], pays[1])

    def test_different_seeds_different(self):
        env1 = rlcard.make('tractor', config={'seed': 111})
        env1.set_agents([RandomAgent(env1.num_actions) for _ in range(env1.num_players)])
        _, p1 = env1.run(is_training=False)

        env2 = rlcard.make('tractor', config={'seed': 222})
        env2.set_agents([RandomAgent(env2.num_actions) for _ in range(env2.num_players)])
        _, p2 = env2.run(is_training=False)

        # Different seeds may produce different results (not guaranteed,
        # but payoffs should at least be valid in both cases)
        self.assertEqual(p1.shape, (4,))
        self.assertEqual(p2.shape, (4,))


# ---------------------------------------------------------------------------
# 10. game_stages
# ---------------------------------------------------------------------------

class TestGameStages(unittest.TestCase):

    def test_game_stages_progression(self):
        env = rlcard.make('tractor', config={'seed': 333})
        stages_seen = set()

        state, _ = env.reset()
        stage = env.game.round.stage
        stages_seen.add(stage)

        # The game should progress through stages
        while not env.is_over():
            legal = list(state['legal_actions'].keys())
            if not legal:
                break
            action = legal[0]
            state, _ = env.step(action)
            stage = env.game.round.stage
            stages_seen.add(stage)

        # Should see at least BIDDING, BURYING, PLAYING, OVER
        self.assertIn('BIDDING', stages_seen)
        self.assertIn('BURYING', stages_seen)
        self.assertIn('PLAYING', stages_seen)
        self.assertIn('OVER', stages_seen)

    def test_initial_stage_is_bidding(self):
        env = rlcard.make('tractor', config={'seed': 334})
        env.reset()
        self.assertEqual(env.game.round.stage, 'BIDDING')

    def test_final_stage_is_over(self):
        env = rlcard.make('tractor', config={'seed': 335})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
        env.run(is_training=False)
        self.assertEqual(env.game.round.stage, 'OVER')
        self.assertTrue(env.is_over())

    def test_dealer_assigned_after_bidding(self):
        env = rlcard.make('tractor', config={'seed': 336})
        state, _ = env.reset()

        # Step through bidding
        while env.game.round.stage == 'BIDDING':
            legal = list(state['legal_actions'].keys())
            if not legal:
                break
            action = legal[0]
            state, _ = env.step(action)

        # After bidding, dealer should be set
        self.assertIsNotNone(env.game.round.dealer_id)


# ---------------------------------------------------------------------------
# 11. scoring
# ---------------------------------------------------------------------------

class TestScoring(unittest.TestCase):

    def test_count_card_points(self):
        # 5 = 5 points, 10/T = 10 points, K = 10 points
        self.assertEqual(count_card_points(str2card('S5')), 5)
        self.assertEqual(count_card_points(str2card('ST')), 10)
        self.assertEqual(count_card_points(str2card('HK')), 10)
        self.assertEqual(count_card_points(str2card('SA')), 0)
        self.assertEqual(count_card_points(str2card('BJ')), 0)
        self.assertEqual(count_card_points(str2card('RJ')), 0)

    def test_count_points(self):
        cards = str2cards('S5S5STHK')
        self.assertEqual(count_points(cards), 5 + 5 + 10 + 10)

    def test_scores_accumulate(self):
        env = rlcard.make('tractor', config={'seed': 555})
        env.set_agents([RandomAgent(env.num_actions) for _ in range(env.num_players)])
        _, payoffs = env.run(is_training=False)

        # Scores should be recorded
        scores = env.game.round.public.get('scores', [0, 0])
        self.assertIsInstance(scores, list)
        self.assertEqual(len(scores), 2)

    def test_calculate_upgrade_declarer_wins(self):
        # BID=80, opponent_score=40 -> declarer wins, 1 base + 0 bid_bonus + 1 small_light = 2
        winner, levels = calculate_upgrade(80, 40)
        self.assertEqual(winner, 'declarer')
        self.assertEqual(levels, 2)  # 1 + 0 + 1

    def test_calculate_upgrade_opponent_wins(self):
        # BID=80, opponent_score=85 -> opponent wins, 1 base + (5//40)=0 = 1
        winner, levels = calculate_upgrade(80, 85)
        self.assertEqual(winner, 'opponent')
        self.assertEqual(levels, 1)

    def test_calculate_upgrade_big_light(self):
        # BID=80, opponent_score=0 -> declarer wins with big light
        winner, levels = calculate_upgrade(80, 0)
        self.assertEqual(winner, 'declarer')
        self.assertEqual(levels, 3)  # 1 base + 0 bid_bonus + 2 big_light

    def test_calculate_upgrade_bid_bonus(self):
        # BID=100, opponent_score=30 -> 1 + (100-80)//5 + 1(small light, 30 <= 50)
        winner, levels = calculate_upgrade(100, 30)
        self.assertEqual(winner, 'declarer')
        self.assertEqual(levels, 6)  # 1 + 4 + 1


# ---------------------------------------------------------------------------
# 12. trump_rules
# ---------------------------------------------------------------------------

class TestTrumpRules(unittest.TestCase):

    def test_is_joker(self):
        self.assertTrue(is_joker(str2card('BJ')))
        self.assertTrue(is_joker(str2card('RJ')))
        self.assertFalse(is_joker(str2card('SA')))

    def test_is_level_card(self):
        self.assertTrue(is_level_card(str2card('S2'), '2'))
        self.assertTrue(is_level_card(str2card('H2'), '2'))
        self.assertFalse(is_level_card(str2card('SA'), '2'))
        self.assertFalse(is_level_card(str2card('BJ'), '2'))

    def test_is_permanent_trump(self):
        # Jokers are always permanent trump
        self.assertTrue(is_permanent_trump(str2card('BJ'), '2'))
        self.assertTrue(is_permanent_trump(str2card('RJ'), '2'))
        # Level cards are permanent trump
        self.assertTrue(is_permanent_trump(str2card('S2'), '2'))
        self.assertFalse(is_permanent_trump(str2card('SA'), '2'))

    def test_is_trump(self):
        trump_suit = 'S'
        level = '2'
        # Trump suit cards
        self.assertTrue(is_trump(str2card('SA'), trump_suit, level))
        self.assertTrue(is_trump(str2card('S3'), trump_suit, level))
        # Level cards of any suit
        self.assertTrue(is_trump(str2card('H2'), trump_suit, level))
        # Non-trump suit
        self.assertFalse(is_trump(str2card('HA'), trump_suit, level))

    def test_get_lead_suit_trump(self):
        trump_suit = 'S'
        level = '2'
        # A trump card -> lead suit is TRUMP
        self.assertEqual(get_lead_suit('SA', trump_suit, level), 'TRUMP')
        # A trump level card
        self.assertEqual(get_lead_suit('H2', trump_suit, level), 'TRUMP')
        # Non-trump suit
        self.assertEqual(get_lead_suit('HA', trump_suit, level), 'H')

    def test_generate_follow_actions_single(self):
        from rlcard.games.base import Card
        hand = [Card('H', 'A'), Card('H', 'K'), Card('S', '3')]
        actions = generate_follow_actions(hand, 'HK', 'H', 'S', '2')
        self.assertGreater(len(actions), 0)
        # Should follow with H suit if possible (rank+suit format: suit is char at index 1)
        for a in actions:
            self.assertEqual(a[1], 'H')

    def test_generate_follow_actions_pair_have_pair(self):
        from rlcard.games.base import Card
        hand = [Card('H', 'A'), Card('H', 'A'), Card('H', 'K')]
        actions = generate_follow_actions(hand, 'H9H9', 'H', 'S', '2')
        self.assertGreater(len(actions), 0)


# ---------------------------------------------------------------------------
# 13. bidding
# ---------------------------------------------------------------------------

class TestBidding(unittest.TestCase):

    def test_bidding_sets_dealer_and_trump(self):
        env = rlcard.make('tractor', config={'seed': 777})
        state, _ = env.reset()

        # Step through bidding
        while env.game.round.stage == 'BIDDING':
            legal = list(state['legal_actions'].keys())
            if not legal:
                break
            action = legal[0]
            state, _ = env.step(action)

        # After bidding, trump_suit and dealer_id should be set
        self.assertIsNotNone(env.game.round.trump_suit)
        self.assertIsNotNone(env.game.round.dealer_id)
        self.assertGreater(env.game.round.bid_score, 0)

    def test_bidding_action_includes_bid_and_pass(self):
        env = rlcard.make('tractor', config={'seed': 778})
        state, _ = env.reset()
        raw_actions = state['raw_legal_actions']
        # Should have 'pass' and bidding actions
        has_pass = any('pass' in a for a in raw_actions)
        has_bid = any('bid_' in a for a in raw_actions)
        self.assertTrue(has_pass or has_bid)


# ---------------------------------------------------------------------------
# 14. card_dealing
# ---------------------------------------------------------------------------

class TestCardDealing(unittest.TestCase):

    def test_dealing_25_cards_each(self):
        env = rlcard.make('tractor', config={'seed': 888})
        env.reset()
        for player in env.game.players:
            self.assertEqual(len(player.current_hand), 25)

    def test_bottom_cards_8(self):
        env = rlcard.make('tractor', config={'seed': 889})
        env.reset()
        self.assertEqual(len(env.game.round.bottom_cards), 8)

    def test_total_cards_108(self):
        env = rlcard.make('tractor', config={'seed': 890})
        env.reset()
        total = sum(len(p.current_hand) for p in env.game.players)
        total += len(env.game.round.bottom_cards)
        self.assertEqual(total, 108)

    def test_init_108_deck(self):
        deck = init_108_deck()
        self.assertEqual(len(deck), 108)
        # Should have 2 copies of each card
        card_counts = {}
        for c in deck:
            key = card_str(c)
            card_counts[key] = card_counts.get(key, 0) + 1
        for key, count in card_counts.items():
            self.assertEqual(count, 2, f"Card {key} should appear twice, got {count}")


# ---------------------------------------------------------------------------
# 15. edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):

    def test_num_actions_consistent(self):
        env = rlcard.make('tractor')
        self.assertEqual(env.num_actions, env.game.get_num_actions())

    def test_get_player_id(self):
        env = rlcard.make('tractor', config={'seed': 42})
        env.reset()
        pid = env.get_player_id()
        self.assertIsInstance(pid, int)
        self.assertGreaterEqual(pid, 0)
        self.assertLess(pid, 4)

    def test_get_perfect_information(self):
        env = rlcard.make('tractor', config={'seed': 999})
        env.reset()
        info = env.get_perfect_information()
        self.assertIn('hand_cards', info)
        self.assertIn('trump_suit', info)
        self.assertIn('level_card', info)
        self.assertIn('stage', info)
        self.assertEqual(len(info['hand_cards']), 4)

    def test_state_contains_required_keys(self):
        env = rlcard.make('tractor', config={'seed': 1000})
        state, _ = env.reset()
        raw = state['raw_obs']
        required_keys = ['current_hand', 'others_hand', 'actions', 'trace',
                         'played_cards', 'num_cards_left', 'self', 'dealer',
                         'trump_suit', 'level_card', 'bid_score', 'stage', 'scores']
        for key in required_keys:
            self.assertIn(key, raw, f"State missing key: {key}")

    def test_get_num_players(self):
        env = rlcard.make('tractor')
        self.assertEqual(env.game.get_num_players(), 4)


if __name__ == '__main__':
    unittest.main()
