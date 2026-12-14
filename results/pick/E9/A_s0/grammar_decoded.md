# E9 A: the agents' grammar, decoded from their messages (update 3560)

Source: every message the 13 adults (age >= 900) said for 420 objects, with the thinking speaker
(`messages_by_object.txt`: the most common message per object; `decode.log`, `profile.log`: the counts).

## 1. The words: eight symbols, each one a founding prototype

The community uses 8 of its 32 symbols. Each one marks the usual parts of one founding shape. The numbers are lifts:
how much more often the symbol appears when the part has that value than when the same shapes have another value.

| Symbol | Marks | = usual parts of |
|---|---|---|
| 29 | plain 0.56, green 0.55, horn 0.42 | block (horn green plain) |
| 0  | spike 0.73, striped 0.45 | ball (spike blue striped) |
| 6  | bare 0.63, spotted 0.61, yellow 0.32 | cone (bare yellow spotted) |
| 16 | red 0.63, leaf 0.61 | ring (leaf red dotted) |
| 13 | cap 0.61, white 0.55 | cup (cap white checked) |
| 28 | dotted 0.67, spike 0.39, white 0.37 | bowl (spike white dotted) |
| 23 | checked 0.60, yellow 0.52, horn 0.51 | star (horn yellow checked) |
| 30 | blue 0.63 | blue (ball, box, coin) |

A symbol means "like a <prototype>", not "red" or "spike".

## 2. Nouns: a prototype said twice

| Noun | Shape | In that shape's messages | In other shapes' messages |
|---|---|---|---|
| 29 29 | block | 0.76 | 0.03 |
| 0 0 | ball | 0.69 | 0.03 |
| 6 6 | cone | 0.78 | 0.02 |
| 13 13 | cup | 0.53 | 0.03 |
| 28 28 | bowl | 0.60 | 0.02 |
| 23 23 | star | 0.84 | 0.02 |
| 16 16 | ring | (16 16 is also red) | |

Shapes that came later get compound names made of their parts' prototypes:

| Shape | Usual parts | Name | Reading |
|---|---|---|---|
| bell | bare red plain | 6 16 (0.99 vs 0.10) | cone + ring |
| box | cap blue spotted | 13 30 (0.87 vs 0.04) | cup + blue |
| coin | leaf blue plain | 30 16 (0.98 vs 0.04) | blue + ring |
| vase | cap yellow plain | 23 29 (0.83 vs 0.04) | star + block |
| shape12 | cap green dotted | 28 13 / 13 29 | bowl + cup / cup + block |
| drum | leaf green striped | 29 16 / 0 29 (weakest) | block + ring / ball + block |

## 3. Part values: two prototypes side by side name the part they share

When two adjacent symbols both carry a value, the pair names that value: the intersection of the two prototypes.

| Value | Pair | Lift | Reading |
|---|---|---|---|
| horn | 29 23 | 0.70 | block ∩ star = horn |
| spike | 28 0 | 0.65 | bowl ∩ ball = spike |
| white | 13 28 | 0.61 | cup ∩ bowl = white |
| yellow | 23 6 | 0.49 | star ∩ cone = yellow |
| spotted | 6 13 | 0.56 | cone ∩ cup(box) = spotted |
| checked | 23 13 | 0.53 | star ∩ cup = checked |
| plain | 16 29 | 0.48 | ring(bell) ∩ block = plain |
| bare | 6 16 | 0.44 | cone ∩ ring(bell) = bare |

Values that only one founding prototype has are said with that prototype's symbol alone: blue = 30, dotted = 28, red = 16 (16 16).

## 4. Sentences are chains: each adjacent pair is one meaning

| Object | Message | Gloss |
|---|---|---|
| star, typical | 29 23 23 6 | [29 23 horn] [23 23 star] [23 6 yellow] |
| cone, typical | 23 6 6 13 | [23 6 yellow] [6 6 cone] [6 13 spotted] |
| bowl, typical | 13 28 28 0 | [13 28 white] [28 28 bowl] [28 0 spike] |
| cup, typical | 23 13 13 | [23 13 checked] [13 13 cup] |
| block +SPIKE +WHITE (13/13 adults agree) | 29 29 13 28 0 | [29 29 block] [13 28 white] [28 0 spike] |
| block +CAP +BLUE | 29 29 13 30 | [29 29 block] [13 cap] [30 blue] |
| block +LEAF +BLUE | 30 16 29 29 | [30 blue] [16 leaf] [29 29 block] |
| ball +CAP +YELLOW | 0 0 13 23 6 | [0 0 ball] [13 cap] [23 6 yellow] |
| ball +BARE +WHITE | 6 13 28 0 0 | [6 bare] [13 28 white] [0 0 ball] |

Symbols are shared between neighbouring pairs (13 28 0 = white + spike), so a five-symbol message carries a noun and two
or three part values. Order is loose: modifiers come before or after the noun, which is why symbol-at-position tests
score lowest.

## Why one-symbol tests read zero

No value has a symbol of its own. Each symbol stands for a prototype and carries two or three values. A value is
pinned down by a pair, or by a symbol plus the noun it departs from. A test that asks "which single symbol means
spike?" will always fail on this language.

## Limits

- Agreement between agents is 0.60: alternatives exist (`| second message` column in `messages_by_object.txt`).
- The lifts are 0.4-0.7, not 1.0: some pairs are reused (23 13 is checked and also a bridge to cap).
- One seed, thinking speaker. The learned speaker (no thinking) has not been decoded yet.
