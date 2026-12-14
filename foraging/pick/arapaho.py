"""E10 (13 Dec): Arapaho nouns with number marking, seeded by scripted adults.

The nouns and their plural endings are taken from the SIGMORPHON 2023 glossing shared task's Arapaho data
(github.com/sigmorphon/2023glossingST, data_v2/Arapaho, arp-train-track2-uncovered; CC BY-NC 4.0), where they are
segmented and glossed, e.g. hisei-no' woman-NA.PL, niiboot-no song-NI.PL, wookec-ii cow-NA.PL, ho3-ii arrow-NI.PL.

Arapaho nouns are animate (NA) or inanimate (NI); the class is grammatical, not biological (tree and rock are animate).
The plural ending depends on the noun: -no', -ho', -ii, -uu for these animate nouns; -no, -ii, -uu for these inanimate
ones.  An object that is more than one (two or three) takes its noun's plural ending; one object takes the bare stem.

Symbols: shape s is symbol s (its stem); the endings follow, one symbol per form (-ii and -uu are the same form in both
classes).  Agents see only symbol ids; the forms here are for reading the results.
"""

# (stem, English, class, plural ending, frequency weight)  -- in shape order
NOUNS = (
    ("hisei", "woman", "NA", "no'", 3),
    ("wookec", "cow", "NA", "ii", 3),
    ("nii'eihii", "eagle", "NA", "ho'", 1),
    ("wox", "bear", "NA", "uu", 1),
    ("hohoot", "tree", "NA", "no'", 1),
    ("hoh'onookee", "rock", "NA", "no'", 1),
    ("niiboot", "song", "NI", "no", 3),
    ("ho3", "arrow", "NI", "ii", 1),
    ("woxu'", "medicine", "NI", "uu", 3),
    ("wo'oh", "shoe", "NI", "no", 1),
    ("biibinoot", "berry", "NI", "no", 1),
    ("yookox", "willow", "NI", "uu", 1),
)
ENDINGS = ("no'", "ho'", "ii", "uu", "no")
N_NOUNS = len(NOUNS)
PLURAL_OF = tuple(ENDINGS.index(n[3]) for n in NOUNS)       # each noun's ending, as an index into ENDINGS
WEIGHTS = tuple(n[4] for n in NOUNS)
WUG = (5, 9)                                                  # rock (NA, -no') and shoe (NI, -no): plural never heard from the adults


def symbol_names(vocab):
    """Readable names for symbol ids (stems, endings, spare)."""
    names = [n[0] for n in NOUNS] + ['-' + e for e in ENDINGS]
    return names + [f'x{i}' for i in range(len(names), vocab)]

# 14 Dec: the shared noun-grammar interface (english.py has the same): symbols after the stems, and the symbols the
# adults say for more than one of each noun.
N_EXTRA = len(ENDINGS)
PLURAL_FORMS = tuple((s, N_NOUNS + PLURAL_OF[s]) for s in range(N_NOUNS))
