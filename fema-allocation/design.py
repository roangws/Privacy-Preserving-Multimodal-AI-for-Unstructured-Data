"""Fixed FEMA allocation conditions and single-fit accounting."""
import math

RULES = ("equal", "adaptive", "corrected")
INTACT = RULES + ("random", "strong", "fixed60", "fixed40")
CASES = [(10, "clean", rule) for rule in INTACT]
CASES += [(m, "clean", rule) for m in (4, 6, 8) for rule in RULES]
CASES += [(10, mask, rule) for mask in ("a50", "a100", "b50", "b100") for rule in RULES]


def key(m, mask, rule):
    return f"{m}-{mask}-{rule}"


def scales(m, w):
    return [0.5*m*math.sqrt(1.5/x) for x in (w, 1-w, .5)]


def next_share(rule, energy, floor, coin):
    if rule in ("equal", "fixed60", "fixed40"):
        return {"equal": .5, "fixed60": .6, "fixed40": .4}[rule]
    if rule == "random":
        return .65 if coin else .35
    if rule not in ("adaptive", "corrected", "strong"):
        raise ValueError(rule)
    signals = [math.sqrt(max(0., e - (f if rule == "corrected" else 0.)))
               for e, f in zip(energy, floor, strict=True)]
    a, b = signals
    return .5 + (.45 if rule == "strong" else .15)*(a-b)/(a+b+1e-12)


def jobs():
    for j in range(1,21):
        yield "movie", 1, 105000+j
        for fold in range(1,6):
            yield "sound", fold, 106000+j
