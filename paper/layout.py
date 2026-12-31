import protocol as p

E, M, R = [p.GROUPS[k] for k in ("EVM", "MIX", "RING")]
COLS = {
    14: E,
    28: E + M,
    29: E + R,
    33: E + M + list(range(19, 24)),
    43: E + M + R,
    48: list(range(48)),
}
DIMS = list(COLS)
assert COLS[28] == p.IDX
TEST = ("flat", "reference", "long", "tv_fast")
SEEDS = p.SEEDS


def names(n):
    return [p.NAMES[i] for i in COLS[n]]
