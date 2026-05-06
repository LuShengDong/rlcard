''' Tractor game utilities
'''
import functools
import collections
import itertools
import numpy as np

from rlcard.games.base import Card

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITS = ['S', 'H', 'D', 'C']
RANKS = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2']
RANK_ORDER = {r: i for i, r in enumerate(RANKS)}  # A=0 (highest), 2=12

# Point values
POINT_RANKS = {'5': 5, '10': 10, 'T': 10, 'K': 10}

# Card type indices for encoding (54 unique types)
CARD_TYPES = []
for suit in SUITS:
    for rank in RANKS:
        CARD_TYPES.append(rank + suit)
CARD_TYPES.append('BJ')
CARD_TYPES.append('RJ')

CARD_TYPE_INDEX = {ct: i for i, ct in enumerate(CARD_TYPES)}


def init_108_deck():
    ''' Create a 108-card deck (2 standard 54-card decks).

    Returns:
        list: 108 Card objects
    '''
    deck = []
    for _ in range(2):
        for suit in SUITS:
            for rank in RANKS:
                deck.append(Card(suit, rank))
        deck.append(Card('BJ', ''))
        deck.append(Card('RJ', ''))
    return deck


# ---------------------------------------------------------------------------
# Card helper functions
# ---------------------------------------------------------------------------

def card_str(card):
    ''' Get string representation: rank+suit for regular cards, suit for jokers. '''
    if card.suit in ('BJ', 'RJ'):
        return card.suit
    return card.rank + card.suit


def cards2str(cards):
    ''' Convert list of Card objects to concatenated string. '''
    return ''.join(card_str(c) for c in cards)


def str2card(s):
    ''' Convert a 2-char string back to a Card.

    Accepts both 'rank+suit' (e.g., 'AS') and 'suit+rank' (e.g., 'SA') formats.
    '''
    if s == 'BJ':
        return Card('BJ', '')
    if s == 'RJ':
        return Card('RJ', '')
    # Determine format: if first char is a suit letter, it's suit+rank
    if s[0] in SUITS:
        suit, rank = s[0], s[1]
    else:
        rank, suit = s[0], s[1]
    return Card(suit, rank)


def str2cards(s):
    ''' Convert action string to list of Card objects.

    Accepts both 'rank+suit' and 'suit+rank' formats.
    '''
    cards = []
    i = 0
    while i < len(s):
        if s[i:i+2] == 'BJ':
            cards.append(Card('BJ', ''))
            i += 2
        elif s[i:i+2] == 'RJ':
            cards.append(Card('RJ', ''))
            i += 2
        elif i + 1 < len(s):
            # Determine format from first pair
            if s[i] in SUITS:
                # suit+rank format
                cards.append(Card(s[i], s[i+1]))
            else:
                # rank+suit format
                cards.append(Card(s[i+1], s[i]))
            i += 2
        else:
            i += 1
    return cards


def get_card_key(card):
    ''' Unique key for a card type (ignoring which copy). '''
    if card.suit in ('BJ', 'RJ'):
        return card.suit
    return card.rank + card.suit


def card_to_index(card):
    ''' Map a card to its type index (0-53). '''
    key = get_card_key(card)
    return CARD_TYPE_INDEX[key]


# ---------------------------------------------------------------------------
# Trump / suit classification
# ---------------------------------------------------------------------------

def is_joker(card):
    return card.suit in ('BJ', 'RJ')


def is_level_card(card, level_card_rank):
    ''' Check if card is a level card (the rank that is the current level). '''
    if is_joker(card):
        return False
    return card.rank == level_card_rank


def is_permanent_trump(card, level_card_rank):
    ''' Permanent trump: jokers and level cards of any suit. '''
    return is_joker(card) or card.rank == level_card_rank


def is_trump(card, trump_suit, level_card_rank):
    ''' Check if card belongs to the trump suit. '''
    if is_permanent_trump(card, level_card_rank):
        return True
    if is_joker(card):
        return True
    return card.suit == trump_suit


def get_card_suit(card, trump_suit, level_card_rank):
    ''' Get effective suit of a card considering trump. '''
    if is_trump(card, trump_suit, level_card_rank):
        return 'TRUMP'
    return card.suit


# ---------------------------------------------------------------------------
# Card sorting and ranking
# ---------------------------------------------------------------------------

def get_trump_rank(card, trump_suit, level_card_rank):
    ''' Get the rank of a trump card within the trump ordering.

    Lower number = higher card. Ranking:
      0: RJ
      1: BJ
      2: trump suit level card
      3: other suit level cards
      4+: trump suit non-level cards by rank order (A,K,Q,J,T,9,8,7,6,5,4,3,2, skip level)
    '''
    if card.suit == 'RJ':
        return 0
    if card.suit == 'BJ':
        return 1
    if card.rank == level_card_rank:
        if card.suit == trump_suit:
            return 2
        else:
            return 3
    # Trump suit non-level card
    if card.suit == trump_suit:
        rank_idx = RANK_ORDER[card.rank]
        # Adjust for level card being removed from the sequence
        level_idx = RANK_ORDER[level_card_rank]
        if rank_idx < level_idx:
            return 4 + rank_idx
        else:
            return 4 + rank_idx - 1
    return 999  # not trump


def get_side_suit_rank(card, level_card_rank):
    ''' Get the rank of a side suit card within its suit.

    Lower = higher. A=0, K=1, ..., 2=12 (skip level card).
    Jokers are not side-suit cards; returns a large sentinel.
    '''
    if is_joker(card):
        return 999
    rank_idx = RANK_ORDER[card.rank]
    level_idx = RANK_ORDER[level_card_rank]
    if rank_idx < level_idx:
        return rank_idx
    else:
        return rank_idx - 1


def tractor_sort_key(card, trump_suit, level_card_rank):
    ''' Sort key for a single card.

    Cards are sorted: trump first (high to low), then side suits (S,H,D,C order,
    each suit high to low). Within same suit+rank, stable order.
    '''
    if is_trump(card, trump_suit, level_card_rank):
        suit_priority = 0
        rank_value = get_trump_rank(card, trump_suit, level_card_rank)
    else:
        suit_priority = SUITS.index(card.suit) + 1
        rank_value = get_side_suit_rank(card, level_card_rank)
    return (suit_priority, rank_value)


def sort_cards(cards, trump_suit, level_card_rank):
    ''' Sort cards by tractor ordering (trump first, then side suits). '''
    key_fn = functools.cmp_to_key(
        lambda a, b: _cmp_cards(a, b, trump_suit, level_card_rank)
    )
    return sorted(cards, key=key_fn)


def _cmp_cards(a, b, trump_suit, level_card_rank):
    ka = tractor_sort_key(a, trump_suit, level_card_rank)
    kb = tractor_sort_key(b, trump_suit, level_card_rank)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


def sort_cards_by_suit(cards, suit, trump_suit, level_card_rank):
    ''' Sort cards within a specific suit (or trump). '''
    if suit == 'TRUMP':
        filtered = [c for c in cards if is_trump(c, trump_suit, level_card_rank)]
    else:
        filtered = [c for c in cards
                    if c.suit == suit and not is_trump(c, trump_suit, level_card_rank)]
    return sort_cards(filtered, trump_suit, level_card_rank)


# ---------------------------------------------------------------------------
# Pattern recognition
# ---------------------------------------------------------------------------

SINGLE = 'single'
PAIR = 'pair'
TRACTOR = 'tractor'
THROW = 'throw'


def get_pattern_type(cards, trump_suit=None, level_card_rank=None):
    ''' Identify the pattern type of a set of cards.

    Args:
        cards (list): List of Card objects
        trump_suit (str): Current trump suit (needed for tractor detection)
        level_card_rank (str): Current level card rank (needed for tractor detection)

    Returns:
        str: One of SINGLE, PAIR, TRACTOR, THROW
    '''
    n = len(cards)
    if n == 0:
        return None
    if n == 1:
        return SINGLE
    if n == 2:
        if is_same_card(cards[0], cards[1]):
            return PAIR
        return THROW  # two different single cards (following without a pair)
    # n >= 3: check for tractor (4+ cards, all pairs, consecutive ranks)
    if n >= 4 and n % 2 == 0 and trump_suit is not None and level_card_rank is not None:
        if _is_consecutive_pairs(cards, trump_suit, level_card_rank):
            return TRACTOR
    return THROW


def _is_consecutive_pairs(cards, trump_suit, level_card_rank):
    ''' Check if cards form consecutive pairs (a tractor/连对).

    A tractor is 2+ consecutive pairs of the same effective suit.
    All cards must be in pairs, and the pairs must have consecutive
    effective ranks within their suit context.

    Args:
        cards (list): List of Card objects (must be 4+, even count)
        trump_suit (str): Current trump suit
        level_card_rank (str): Current level card rank

    Returns:
        bool: True if cards form a valid tractor
    '''
    n = len(cards)
    if n < 4 or n % 2 != 0:
        return False

    # Group by unique card key (suit+rank for normal, suit for jokers)
    groups = {}
    for c in cards:
        key = get_card_key(c)
        if key not in groups:
            groups[key] = []
        groups[key].append(c)

    # Each group must be exactly a pair (2 cards)
    for group in groups.values():
        if len(group) != 2:
            return False

    # Determine effective suit from first card
    if is_trump(cards[0], trump_suit, level_card_rank):
        effective_suit = 'TRUMP'
    else:
        effective_suit = cards[0].suit

    # All cards must be in the same effective suit
    for c in cards:
        if effective_suit == 'TRUMP':
            if not is_trump(c, trump_suit, level_card_rank):
                return False
        else:
            if is_trump(c, trump_suit, level_card_rank) or c.suit != effective_suit:
                return False

    # Get effective rank for each pair (one representative per group)
    pair_ranks = []
    for key, group in groups.items():
        c = group[0]
        if effective_suit == 'TRUMP':
            pair_ranks.append(get_trump_rank(c, trump_suit, level_card_rank))
        else:
            pair_ranks.append(get_side_suit_rank(c, level_card_rank))

    pair_ranks.sort()

    # Check that ranks are consecutive
    for i in range(1, len(pair_ranks)):
        if pair_ranks[i] != pair_ranks[i - 1] + 1:
            return False

    return True


def is_same_card(a, b):
    ''' Check if two cards are identical (same suit and rank). '''
    if a.suit in ('BJ', 'RJ') and b.suit in ('BJ', 'RJ'):
        return a.suit == b.suit
    return a.suit == b.suit and a.rank == b.rank


def decompose_cards(cards, trump_suit=None, level_card_rank=None):
    ''' Decompose a set of cards into pattern components.

    Returns list of (type, cards) tuples.
    '''
    if len(cards) == 1:
        return [(SINGLE, list(cards))]
    if len(cards) == 2:
        if is_same_card(cards[0], cards[1]):
            return [(PAIR, list(cards))]
        else:
            return [(SINGLE, [cards[0]]), (SINGLE, [cards[1]])]
    # Check for tractor
    if len(cards) >= 4 and len(cards) % 2 == 0 and trump_suit is not None \
            and level_card_rank is not None:
        if _is_consecutive_pairs(cards, trump_suit, level_card_rank):
            return [(TRACTOR, list(cards))]
    return [(THROW, list(cards))]


# ---------------------------------------------------------------------------
# Card comparison (same type, same suit)
# ---------------------------------------------------------------------------

def compare_single(a, b, trump_suit, level_card_rank):
    ''' Compare two single cards. Returns 1 if a > b, -1 if a < b, 0 if equal. '''
    a_trump = is_trump(a, trump_suit, level_card_rank)
    b_trump = is_trump(b, trump_suit, level_card_rank)

    if a_trump and b_trump:
        ra = get_trump_rank(a, trump_suit, level_card_rank)
        rb = get_trump_rank(b, trump_suit, level_card_rank)
        if ra < rb:
            return 1
        if ra > rb:
            return -1
        return 0
    elif a_trump:
        return 1
    elif b_trump:
        return -1
    else:
        # Both side suit, same suit?
        if a.suit == b.suit:
            ra = get_side_suit_rank(a, level_card_rank)
            rb = get_side_suit_rank(b, level_card_rank)
            if ra < rb:
                return 1
            if ra > rb:
                return -1
            return 0
        else:
            # Different side suits - can't compare directly
            return 0


def compare_pair(pair_a, pair_b, trump_suit, level_card_rank):
    ''' Compare two pairs. Each pair is 2 cards. '''
    return compare_single(pair_a[0], pair_b[0], trump_suit, level_card_rank)


def _is_valid_throw(throw_cards, other_hands, trump_suit, level_card_rank):
    ''' Check whether a throw (甩牌) is legally valid.

    A throw is valid if every component card/combination is the largest of its
    type in its effective suit — meaning no other player holds a card that
    could beat it. This is checked across all other players' hands.

    Args:
        throw_cards (list): List of Card objects to throw.
        other_hands (list): List of card-lists, one per other player who still
                            has cards. May be empty.
        trump_suit (str or None): Current trump suit.
        level_card_rank (str): Current level card rank.

    Returns:
        bool: True if the throw is valid.
    '''
    if not other_hands:
        return True

    components = decompose_cards(throw_cards, trump_suit, level_card_rank)

    for comp_type, comp_cards in components:
        lead_card = comp_cards[0]
        is_lead_trump = is_trump(lead_card, trump_suit, level_card_rank)

        for other_hand in other_hands:
            # Collect other players' cards that can challenge this component
            challenging = []
            for oc in other_hand:
                oc_trump = is_trump(oc, trump_suit, level_card_rank)
                if is_lead_trump and oc_trump:
                    challenging.append(oc)
                elif not is_lead_trump and not oc_trump \
                        and oc.suit == lead_card.suit:
                    challenging.append(oc)

            if comp_type == SINGLE:
                for oc in challenging:
                    if compare_single(oc, lead_card, trump_suit,
                                      level_card_rank) > 0:
                        return False
            elif comp_type == PAIR:
                groups = _group_hand_by_type(challenging)
                for key, cards in groups.items():
                    if len(cards) >= 2:
                        if compare_pair(cards[:2], comp_cards, trump_suit,
                                        level_card_rank) > 0:
                            return False
            elif comp_type == TRACTOR:
                tractors = _build_tractors_from_group(
                    challenging,
                    'TRUMP' if is_lead_trump else lead_card.suit,
                    trump_suit, level_card_rank)
                for t_action in tractors:
                    t_cards = str2cards(t_action)
                    if len(t_cards) >= len(comp_cards):
                        if compare_pair([t_cards[0]], [comp_cards[0]],
                                        trump_suit, level_card_rank) > 0:
                            return False

    return True


# ---------------------------------------------------------------------------
# Legal action generation (simplified: SINGLE and PAIR only)
# ---------------------------------------------------------------------------

def _group_hand_by_type(hand):
    ''' Group hand cards by their type key (rank+suit for normal, suit for jokers). '''
    groups = collections.defaultdict(list)
    for c in hand:
        key = get_card_key(c)
        groups[key].append(c)
    return groups


def generate_single_actions(hand):
    ''' Generate all possible single-card plays. '''
    actions = []
    seen = set()
    for c in hand:
        key = card_str(c)
        if key not in seen:
            actions.append(key)
            seen.add(key)
    return actions


def generate_pair_actions(hand):
    ''' Generate all possible pair plays (two identical cards). '''
    groups = _group_hand_by_type(hand)
    actions = []
    for key, cards in groups.items():
        if len(cards) >= 2:
            actions.append(key + key)
    return actions


def generate_lead_actions(hand, trump_suit=None, level_card_rank=None,
                          other_hands=None):
    ''' Generate all possible lead actions (Single + Pair + Tractor + Throw). '''
    actions = generate_single_actions(hand)
    actions.extend(generate_pair_actions(hand))
    if trump_suit is not None and level_card_rank is not None:
        actions.extend(generate_tractor_actions(hand, trump_suit, level_card_rank))
    # Generate throw actions if other_hands data is available
    if other_hands is not None and trump_suit is not None \
            and level_card_rank is not None:
        actions.extend(_generate_throw_actions(hand, other_hands,
                                                trump_suit, level_card_rank))
    return actions


def _generate_throw_actions(hand, other_hands, trump_suit, level_card_rank):
    ''' Generate valid throw (甩牌) combinations from hand.

    A throw consists of cards from the same effective suit (or all trump)
    that the player leads, asserting they are the largest remaining cards
    of their type. Only structurally valid throws are generated and each
    is validated via _is_valid_throw.

    For pragmatism, only generate throws with up to 6 cards per suit.
    '''
    actions = []
    # Group hand by effective suit
    trump_cards = []
    side_cards = {s: [] for s in SUITS}
    for c in hand:
        if is_trump(c, trump_suit, level_card_rank):
            trump_cards.append(c)
        else:
            side_cards[c.suit].append(c)

    for suit_cards in [trump_cards] + list(side_cards.values()):
        if len(suit_cards) < 2:
            continue
        # Generate all combinations of 2-6 cards as potential throws
        n = len(suit_cards)
        max_combo = min(n, 6)
        for combo_size in range(2, max_combo + 1):
            for combo in _combinations(suit_cards, combo_size):
                combo_list = list(combo)
                # Must decompose as THROW (not already a pair/tractor)
                components = decompose_cards(combo_list, trump_suit,
                                             level_card_rank)
                if components and components[0][0] == THROW:
                    if _is_valid_throw(combo_list, other_hands,
                                       trump_suit, level_card_rank):
                        actions.append(''.join(card_str(c) for c in combo_list))
    return actions


def _combinations(items, k):
    ''' Generate all k-combinations from items list. '''
    if k == 0:
        yield []
        return
    for i in range(len(items) - k + 1):
        for rest in _combinations(items[i + 1:], k - 1):
            yield [items[i]] + rest


def generate_tractor_actions(hand, trump_suit, level_card_rank):
    ''' Generate all valid tractor plays from a hand.

    Groups cards by effective suit (trump or side suit), finds
    consecutive rank sequences where each rank has >= 2 cards,
    and generates all valid tractor combinations (minimum 2 consecutive pairs).

    Args:
        hand (list): List of Card objects
        trump_suit (str): Current trump suit
        level_card_rank (str): Current level card rank

    Returns:
        list: Action strings for all valid tractor plays
    '''
    trump_cards = []
    side_cards = {s: [] for s in SUITS}

    for c in hand:
        if is_trump(c, trump_suit, level_card_rank):
            trump_cards.append(c)
        else:
            side_cards[c.suit].append(c)

    actions = []
    actions.extend(_build_tractors_from_group(trump_cards, 'TRUMP',
                                              trump_suit, level_card_rank))
    for suit in SUITS:
        if side_cards[suit]:
            actions.extend(_build_tractors_from_group(side_cards[suit], suit,
                                                      trump_suit, level_card_rank))
    return actions


def _build_tractors_from_group(cards, effective_suit, trump_suit, level_card_rank):
    ''' Build all tractor combinations from a group of same-effective-suit cards.

    Returns list of action strings.
    '''
    # Count cards by unique key
    rank_counts = {}
    for c in cards:
        key = get_card_key(c)
        rank_counts[key] = rank_counts.get(key, 0) + 1

    # Collect ranks with >= 2 cards and their effective rank ordering
    ranks_with_pairs = []
    for key, count in rank_counts.items():
        if count >= 2:
            rep = next(c for c in cards if get_card_key(c) == key)
            if effective_suit == 'TRUMP':
                eff_rank = get_trump_rank(rep, trump_suit, level_card_rank)
            else:
                eff_rank = get_side_suit_rank(rep, level_card_rank)
            ranks_with_pairs.append((eff_rank, key))

    # Sort by effective rank
    ranks_with_pairs.sort(key=lambda x: x[0])

    if len(ranks_with_pairs) < 2:
        return []

    # Find consecutive runs and generate all sub-sequences of length >= 2
    actions = []
    i = 0
    while i < len(ranks_with_pairs):
        j = i
        while j + 1 < len(ranks_with_pairs) and \
                ranks_with_pairs[j + 1][0] == ranks_with_pairs[j][0] + 1:
            j += 1

        run_len = j - i + 1
        if run_len >= 2:
            for length in range(2, run_len + 1):
                for start in range(i, j - length + 2):
                    tractor_str = ''
                    for k in range(start, start + length):
                        key = ranks_with_pairs[k][1]
                        tractor_str += key + key
                    actions.append(tractor_str)

        i = j + 1

    return actions


def get_cards_of_suit(hand, suit, trump_suit, level_card_rank):
    ''' Get all cards of a specific suit (or trump) from hand. '''
    if suit == 'TRUMP':
        return [c for c in hand if is_trump(c, trump_suit, level_card_rank)]
    else:
        return [c for c in hand
                if c.suit == suit and not is_trump(c, trump_suit, level_card_rank)]


def generate_follow_actions(hand, lead_action_str, lead_suit, trump_suit, level_card_rank):
    ''' Generate legal follow actions for a given lead.

    Args:
        hand (list): Player's current hand (Card objects)
        lead_action_str (str): The lead action string (e.g., 'SA' or 'SASA')
        lead_suit (str): The suit of the lead ('TRUMP' or one of S,H,D,C)
        trump_suit (str): Current trump suit
        level_card_rank (str): Current level card rank

    Returns:
        list: List of legal action strings
    '''
    lead_cards = str2cards(lead_action_str)
    lead_count = len(lead_cards)
    lead_pattern = get_pattern_type(lead_cards, trump_suit, level_card_rank)

    suit_cards = get_cards_of_suit(hand, lead_suit, trump_suit, level_card_rank)
    trump_cards = get_cards_of_suit(hand, 'TRUMP', trump_suit, level_card_rank)

    actions = []

    if lead_pattern == SINGLE:
        if len(suit_cards) > 0:
            seen = set()
            for c in suit_cards:
                key = card_str(c)
                if key not in seen:
                    actions.append(key)
                    seen.add(key)
        else:
            for c in hand:
                actions.append(card_str(c))
            seen = set()
            actions = [a for a in actions if not (a in seen or seen.add(a))]

    elif lead_pattern == PAIR:
        suit_groups = _group_hand_by_type(suit_cards)
        suit_pairs = {k: v for k, v in suit_groups.items() if len(v) >= 2}

        if len(suit_pairs) > 0:
            for key in suit_pairs:
                actions.append(key + key)
        elif len(suit_cards) >= 2:
            suit_strs = [card_str(c) for c in suit_cards]
            for i in range(len(suit_strs)):
                for j in range(i + 1, len(suit_strs)):
                    actions.append(suit_strs[i] + suit_strs[j])
        elif len(suit_cards) == 1:
            s_str = card_str(suit_cards[0])
            for c in hand:
                if not is_same_card(c, suit_cards[0]):
                    actions.append(s_str + card_str(c))
            seen = set()
            actions = [a for a in actions if not (a in seen or seen.add(a))]
        else:
            trump_groups = _group_hand_by_type(trump_cards)
            trump_pairs = {k: v for k, v in trump_groups.items() if len(v) >= 2}
            for key in trump_pairs:
                actions.append(key + key)
            hand_strs = [card_str(c) for c in hand]
            for i in range(len(hand_strs)):
                for j in range(i + 1, len(hand_strs)):
                    actions.append(hand_strs[i] + hand_strs[j])
            seen = set()
            actions = [a for a in actions if not (a in seen or seen.add(a))]

    elif lead_pattern == TRACTOR:
        # Lead is a tractor (2+ consecutive pairs)
        tractor_len = lead_count  # number of cards in the tractor

        if len(suit_cards) >= tractor_len:
            # Has enough suit cards to potentially match
            suit_tractors = _build_tractors_from_group(
                suit_cards, lead_suit, trump_suit, level_card_rank
            )
            for t_str in suit_tractors:
                t_cards = str2cards(t_str)
                if len(t_cards) == tractor_len:
                    actions.append(t_str)
            # Also: play N suit cards even if not a tractor
            suit_strs = [card_str(c) for c in suit_cards]
            _add_n_card_combinations(actions, suit_strs, tractor_len)
        elif len(suit_cards) > 0:
            # Some suit cards but not enough: play all suit cards + fillers
            suit_strs = [card_str(c) for c in suit_cards]
            fill_from = [card_str(c) for c in hand
                         if c not in suit_cards]
            _add_partial_suit_combinations(actions, suit_strs, fill_from, tractor_len)
        else:
            # No suit cards: free play
            trump_tractors = _build_tractors_from_group(
                trump_cards, 'TRUMP', trump_suit, level_card_rank
            )
            for t_str in trump_tractors:
                t_cards = str2cards(t_str)
                if len(t_cards) == tractor_len:
                    actions.append(t_str)
            hand_strs = [card_str(c) for c in hand]
            _add_n_card_combinations(actions, hand_strs, tractor_len)

    elif lead_pattern == THROW:
        # Lead is N unrelated cards (throw/multi-card play)
        if len(suit_cards) >= lead_count:
            suit_strs = [card_str(c) for c in suit_cards]
            _add_n_card_combinations(actions, suit_strs, lead_count)
        elif len(suit_cards) > 0:
            suit_strs = [card_str(c) for c in suit_cards]
            fill_from = [card_str(c) for c in hand
                         if c not in suit_cards]
            _add_partial_suit_combinations(actions, suit_strs, fill_from, lead_count)
        else:
            hand_strs = [card_str(c) for c in hand]
            _add_n_card_combinations(actions, hand_strs, lead_count)

    return actions


def _add_n_card_combinations(actions, strs, n):
    ''' Add all combinations of n strings from strs to actions (deduplicated). '''
    if len(strs) < n:
        return
    seen = set(actions)
    for combo in itertools.combinations(strs, n):
        action_str = ''.join(combo)
        if action_str not in seen:
            actions.append(action_str)
            seen.add(action_str)


def _add_partial_suit_combinations(actions, suit_strs, fill_strs, total_n):
    ''' Add combinations: all suit_strs + (total_n - len(suit_strs)) from fill_strs. '''
    need = total_n - len(suit_strs)
    if need <= 0:
        action_str = ''.join(suit_strs[:total_n])
        if action_str not in actions:
            actions.append(action_str)
        return
    seen = set(actions)
    suit_part = ''.join(suit_strs)
    for combo in itertools.combinations(fill_strs, need):
        action_str = suit_part + ''.join(combo)
        if action_str not in seen:
            actions.append(action_str)
            seen.add(action_str)


def get_lead_suit(action_str, trump_suit, level_card_rank):
    ''' Determine the suit of a lead action. '''
    cards = str2cards(action_str)
    # Check if any card is trump
    for c in cards:
        if is_trump(c, trump_suit, level_card_rank):
            return 'TRUMP'
    # All cards should be of the same side suit
    if cards:
        return cards[0].suit
    return None


# ---------------------------------------------------------------------------
# Point counting
# ---------------------------------------------------------------------------

def count_card_points(card):
    ''' Get the point value of a single card. '''
    if is_joker(card):
        return 0
    return POINT_RANKS.get(card.rank, 0)


def count_points(cards):
    ''' Count total points in a set of cards. '''
    return sum(count_card_points(c) for c in cards)


# ---------------------------------------------------------------------------
# Level upgrade calculation
# ---------------------------------------------------------------------------

def calculate_upgrade(bid_score, opponent_score):
    ''' Calculate how many levels the winning side advances.

    Args:
        bid_score (int): The bid score (80, 85, 90, 95, 100)
        opponent_score (int): The opponent (non-declarer) side's total score

    Returns:
        tuple: (winner, levels) where winner is 'declarer' or 'opponent'
    '''
    if opponent_score < bid_score:
        # Declarer side wins
        levels = 1  # base
        levels += (bid_score - 80) // 5  # bid bonus
        if opponent_score == 0:
            levels += 2  # big light
        elif opponent_score <= bid_score // 2:
            levels += 1  # small light
        return ('declarer', levels)
    else:
        # Opponent side wins
        levels = 1
        levels += (opponent_score - bid_score) // 40
        if opponent_score >= bid_score + 80:
            levels += 2
        elif opponent_score >= bid_score + 40:
            levels += 1
        return ('opponent', levels)


# ---------------------------------------------------------------------------
# Multi-hot encoding helpers (for Env)
# ---------------------------------------------------------------------------

def cards_to_onehot(cards_str):
    ''' Convert a cards string to a 54-dim multi-hot vector (counts 0/1/2).

    Handles card strings (rank+suit format like 'SA', 'H5'), jokers ('BJ','RJ'),
    and special non-card action strings ('pass', 'bid_80_S', etc.)
    '''
    vec = np.zeros(54, dtype=np.int8)
    if not cards_str:
        return vec
    i = 0
    n = len(cards_str)
    while i < n:
        if i + 2 <= n and cards_str[i:i+2] == 'BJ':
            vec[CARD_TYPE_INDEX['BJ']] += 1
            i += 2
        elif i + 2 <= n and cards_str[i:i+2] == 'RJ':
            vec[CARD_TYPE_INDEX['RJ']] += 1
            i += 2
        elif i + 1 < n:
            key = cards_str[i] + cards_str[i+1]
            idx = CARD_TYPE_INDEX.get(key)
            if idx is not None:
                vec[idx] += 1
                i += 2
            else:
                i += 1
        else:
            i += 1
    return np.clip(vec, 0, 2)
