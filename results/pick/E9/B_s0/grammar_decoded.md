# E9 B (8 values per part, 512 objects per shape): the grammar, decoded (update 3560)

Same method as A (`profile.log`, `decode.log`, `messages_by_object.txt`; 13 adults, thinking speaker, 537 objects).
The same grammar appeared again, on its own, with different symbols.

Founding shapes -> one symbol that marks that shape's usual parts (lift):
- 19 = cone (horn orange checked): checked 0.78, orange 0.76, horn 0.75
- 12 = cup (ring green striped): green 0.77, ring 0.75, striped 0.66
- 34 = drum (fin black plain): plain 0.71, fin 0.71, black 0.70
- 17 = ball (spike purple starred): spike 0.67, starred 0.65, purple 0.58 (+ checked, from bell)
- 18 = bowl (leaf yellow wavy): yellow 0.77, wavy 0.71
- 35 = ring (cap blue zigzag): zigzag 0.76, blue 0.57
- 37 = star (bare white dotted): white 0.85, dotted 0.30
- 36 = block / coin: red 0.60, zigzag 0.51, spotted 0.49;  3 = knob 0.87 (block's top);  0 = bare 0.86

Nouns = a prototype said twice: 17 17 ball (0.82 vs 0.08), 19 19 cone (0.75), 12 12 cup (0.72), 34 34 drum (0.81),
35 35 ring (0.65), 18 18 bowl (0.57), 3 3 block.
Later shapes = compounds of their parts' prototypes, now near-categorical:
- bell (spike black checked) = 17 34, ball + drum: 0.96 vs 0.10
- box (bare blue plain) = 0 34, bare + drum: 0.99 vs 0.02
- vase (cap purple dotted) = 8 21: 1.00 vs 0.03
- coin (leaf red zigzag) = 23 36: 0.95 vs 0.03
- shape12 (bare yellow striped) = 0 18, bare + bowl: 1.00 vs 0.02

Part values = two prototypes that share it:
- checked 19 17 (cone ∩ ball/bell) 0.82; purple 17 8 (ball ∩ vase) 0.81; spike 17 34 (ball ∩ bell) 0.57;
- zigzag 36 35 (coin ∩ ring) 0.56; plain 34 8 (drum ∩ vase) 0.54; striped 18 12 (shape12 ∩ cup) 0.52.
New in B: some values got a symbol of their own (bare 0, knob 3, white 37, leaf 23): with 8 values the
prototype pairs are not enough to cover every value.

Final numbers: understood with thinking 0.98 / 0.98 / 0.92 on never-met one / two / three-part objects (learned 0.79 /
0.79 / 0.58; all averaged over the 9 adults); agreement 0.53 (lowest pair 0.44), 3.25 names per shape.
