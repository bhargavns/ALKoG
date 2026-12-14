"""E11 (14 Dec): English nouns with number marking, seeded by scripted adults (as E10 did with Arapaho).

Twelve nouns.  The plural is one of four kinds:
    regular  -s     dog -> dogs, cat -> cats, bird -> birds               stem + "-s"           (two symbols)
    regular  -es    box -> boxes, fox -> foxes                            stem + "-es"          (two symbols)
    irregular       man -> men, child -> children, foot -> feet,          a word of its own     (one symbol)
                    tooth -> teeth, mouse -> mice, goose -> geese
    unchanged       sheep -> sheep                                        the stem alone        (one symbol)
One object takes the bare stem.  Frequency: dog, man, child and foot 3x as common (English's irregulars are among its
most common nouns).  Wug nouns: bird (regular) and goose (irregular) are never met as more than one while the adults
speak, so "geese" is never heard.

Symbols: stems 0-11 (shape order), the irregular plurals 12-17 (men, children, feet, teeth, mice, geese), then -s (18)
and -es (19).  Agents see only symbol ids; the forms here are for reading the results.

What it tests that E10 could not: an irregular plural is ONE symbol and a regular one TWO, so the symbol cost favours
keeping "men" while the pull to one rule favours "man -s"; "sheep" is the same for one and many, which the count foil
makes ambiguous.
"""

# (stem, gloss, kind, plural, frequency weight)  -- in shape order
NOUNS = (
    ("dog", "dog", "s", "dogs", 3),
    ("cat", "cat", "s", "cats", 1),
    ("bird", "bird", "s", "birds", 1),
    ("box", "box", "es", "boxes", 1),
    ("fox", "fox", "es", "foxes", 1),
    ("man", "man", "irregular", "men", 3),
    ("child", "child", "irregular", "children", 3),
    ("foot", "foot", "irregular", "feet", 3),
    ("tooth", "tooth", "irregular", "teeth", 1),
    ("mouse", "mouse", "irregular", "mice", 1),
    ("sheep", "sheep", "unchanged", "sheep", 1),
    ("goose", "goose", "irregular", "geese", 1),
)
N_NOUNS = len(NOUNS)
IRREGULAR = tuple(n[3] for n in NOUNS if n[2] == 'irregular')         # their own plural words, in this order
ENDINGS = ("s", "es")
N_EXTRA = len(IRREGULAR) + len(ENDINGS)                               # symbols after the stems
WEIGHTS = tuple(n[4] for n in NOUNS)
WUG = (2, 11)                                                          # bird (-s) and goose (geese): plural never heard


def _plural(s):
    stem, _, kind, pl, _ = NOUNS[s]
    if kind == 's': return (s, N_NOUNS + len(IRREGULAR) + 0)
    if kind == 'es': return (s, N_NOUNS + len(IRREGULAR) + 1)
    if kind == 'irregular': return (N_NOUNS + IRREGULAR.index(pl),)
    return (s,)                                                        # unchanged


PLURAL_FORMS = tuple(_plural(s) for s in range(N_NOUNS))              # symbol ids the adults say for more than one


def symbol_names(vocab):
    """Readable names for symbol ids (stems, irregular plurals, endings, spare)."""
    names = [n[0] for n in NOUNS] + list(IRREGULAR) + ['-' + e for e in ENDINGS]
    return names + [f'x{i}' for i in range(len(names), vocab)]
