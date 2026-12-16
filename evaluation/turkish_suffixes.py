"""Turkish suffixes with vowel harmony and consonant assimilation, used to build the word lists in probes/."""
BACK, FRONT, ROUND, VOICELESS = set("aıou"), set("eiöü"), set("oöuü"), set("fstkçşhp")
VOWELS = BACK | FRONT

ROOTS = ("ev okul kalem masa kapı araba köprü kuş göz deniz orman yol gül köy dağ taş bahçe kedi elma kuzu öğrenci "
         "kutu otobüs pencere duvar çatı defter sandalye anahtar öğretmen kardeş arkadaş ses iş baş yüz el dil "
         "yaz").split()
SEQUENCES = ["lAr", "lAr DAn", "lAr ImIz DAn", "ImIz DA", "lIk lAr", "lIk CI lAr", "sIz lIk", "lI lAr DA",
             "CI lAr ImIz", "lAr DA"]


def last_vowel(word):
    return [c for c in word if c in VOWELS][-1]


def low(word):
    """The vowel written A in a suffix: a or e."""
    return "a" if last_vowel(word) in BACK else "e"


def high(word):
    """The vowel written I in a suffix: ı, i, u or ü."""
    v = last_vowel(word)
    return ("u" if v in ROUND else "ı") if v in BACK else ("ü" if v in ROUND else "i")


def voiced(word, pair):
    """The consonant written D or C in a suffix, e.g. pair "dt": d, or t after a voiceless consonant."""
    return pair[word[-1] in VOICELESS]


def suffix(word, name):
    """Surface form of a suffix after the given word."""
    if name == "lAr":
        return "l" + low(word) + "r"
    if name in ("DA", "DAn"):
        return voiced(word, "dt") + low(word) + name[2:]
    if name == "ImIz":
        return ("" if word[-1] in VOWELS else high(word)) + "m" + high(word) + "z"
    if name in ("lIk", "sIz", "lI"):
        return name[0] + high(word) + name[2:]
    if name == "CI":
        return voiced(word, "cç") + high(word)
    raise ValueError(name)


def suffixed_words():
    """(word, root, suffixes, parts, boundaries) for every root and suffix sequence."""
    for root in ROOTS:
        for names in SEQUENCES:
            parts, word = [root], root
            for name in names.split():
                parts.append(suffix(word, name))
                word += parts[-1]
            yield word, root, names, parts, [len("".join(parts[:i])) for i in range(1, len(parts))]


def minimal_pairs(root):
    """(contrast, correct sentence, incorrect sentence) for one root."""
    a, i, d = low(root), high(root), voiced(root, "dt")
    other_a, other_d = "e" if a == "a" else "a", "d" if d == "t" else "t"
    frames = {"plural": "Bahçedeki {} çok güzeldi.", "locative": "Kedi {} uyuyordu.",
              "ablative": "Çocuk {} korkuyordu.", "accusative": "Dün {} gördüm."}
    forms = [("plural_vowel_harmony", "l" + a + "r", "l" + other_a + "r"),
             ("locative_vowel_harmony", d + a, d + other_a), ("locative_consonant_assimilation", d + a, other_d + a),
             ("ablative_vowel_harmony", d + a + "n", d + other_a + "n"),
             ("ablative_consonant_assimilation", d + a + "n", other_d + a + "n")]
    if root[-1] not in "pçtk":  # these consonants may soften before a vowel, so the accusative is left out
        y = "y" if root[-1] in VOWELS else ""
        forms += [("accusative_backness", y + i, y + {"ı": "i", "i": "ı", "u": "ü", "ü": "u"}[i]),
                  ("accusative_rounding", y + i, y + {"ı": "u", "u": "ı", "i": "ü", "ü": "i"}[i])]
    for contrast, right, wrong in forms:
        frame = frames[contrast.split("_")[0]]
        yield contrast, frame.format(root + right), frame.format(root + wrong)
