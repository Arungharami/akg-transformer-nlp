"""Paired deterministic exploratory corruptions, not guaranteed label-preserving."""
import hashlib
import random
import re


def perturb(text, sample_id, kind, severity, seed):
    if not 0 <= severity <= 1:
        raise ValueError("Severity must be within [0,1]")
    if kind not in {"swap", "case"}:
        raise ValueError("Unknown corruption")
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}|{sample_id}|{kind}".encode()).digest()[:8],"big"))
    # Each eligible word gets at most one operation; nested severity selections.
    words = list(re.finditer(r"[^\W\d_]+", text, flags=re.UNICODE))
    candidates = []
    for w in words:
        t = w.group()
        if kind == "swap":
            positions = [i for i in range(1, len(t)-2) if t[i] != t[i+1]]
            if positions:
                candidates.append((w, rng.choice(positions)))
        elif t.swapcase() != t:
            candidates.append((w, None))
    rng.shuffle(candidates)
    n = int(round(severity*len(candidates)))
    chars = list(text)
    for match, at in candidates[:n]:
        s,e = match.span()
        if kind == "swap":
            i = s+at
            chars[i],chars[i+1] = chars[i+1],chars[i]
        else:
            # Unicode case expansion could shift indices; retain length-preserving edits only.
            repl = match.group().swapcase()
            if len(repl)==e-s:
                chars[s:e] = list(repl)
    output = "".join(chars)
    actual = sum(output[w.start():w.end()] != w.group() for w,_ in candidates)
    return output, {"eligible_words":len(candidates), "modified_words":actual}
