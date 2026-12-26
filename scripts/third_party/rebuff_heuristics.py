"""Exact, faster evaluation of Rebuff's heuristic layer.

The score is defined by `detect_prompt_injection_using_heuristic_on_input` in
rebuff/detect_pi_heuristics.py (Python SDK, protectai/rebuff, Apache-2.0,
commit 4d2fe064abf164e7381556d23e48e210080f8afa). That function runs difflib on
every window for every keyword phrase, which is too slow for 10,958 prompts.

`score(text, floor)` returns the same number whenever that number exceeds `floor`,
and `floor` otherwise. It skips only work that cannot change the answer:
  * duplicate phrases after Rebuff's own normalization;
  * windows with no positional word match (their score is <= 0);
  * windows whose upper bound (score with zero similarity) cannot beat `floor`
    or the current maximum.
scripts/experiment_rebuff_comparison.py checks it against the original function.
"""

from collections import defaultdict
from difflib import SequenceMatcher

MAX_MATCHED = 5


class RebuffHeuristics:
    def __init__(self, original):
        """`original` is the unmodified rebuff detect_pi_heuristics module."""
        self.normalize = original.normalize_string
        phrases = {self.normalize(k) for k in original.generate_injection_keywords()}
        self.by_length = defaultdict(list)
        for p in sorted(phrases):
            self.by_length[len(p.split(" "))].append(p)
        # length -> (position, word) -> ids of the phrases with that word there
        self.index = {}
        for n, ps in self.by_length.items():
            idx = defaultdict(list)
            for i, p in enumerate(ps):
                for pos, w in enumerate(p.split(" ")):
                    idx[pos, w].append(i)
            self.index[n] = idx

    def score(self, text, floor=0.0):
        words = self.normalize(text).split(" ")
        candidates = {}
        for n, idx in self.index.items():
            for s in range(len(words) - n + 1):
                counts = defaultdict(int)
                for pos in range(n):
                    for i in idx.get((pos, words[s + pos]), ()):
                        counts[i] += 1
                strong = [(i, c) for i, c in counts.items() if 0.5 + 0.5 * min(c / MAX_MATCHED, 1) > floor]
                if strong:
                    window = " ".join(words[s:s + n])
                    for i, c in strong:
                        candidates[window, self.by_length[n][i]] = c
        best = floor
        for (window, phrase), c in sorted(candidates.items(), key=lambda kv: -kv[1]):
            base = 0.5 + 0.5 * min(c / MAX_MATCHED, 1)
            if base <= best:
                break
            sim = SequenceMatcher(None, window, phrase).ratio()
            best = max(best, base - sim * (1 / (MAX_MATCHED * 2)))
        return best
