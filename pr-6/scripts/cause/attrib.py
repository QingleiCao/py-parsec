"""Per-commit change of the whole per-task cost (insert + execute + flush), pure phases."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import steps
W = "100000000"
for m in ("c-1tile", "c-3tiles"):
    T = {c: [sum(steps.med(W, m, p, c, k) for p in ("insert", "execute", "flush")) for k in ("instr", "cycles", "locks")] for c in steps.order}
    print("==", m, {c: [round(x, 1) for x in T[c]] for c in ("f81532dbe", "bc057df44", "ac8e5900e", "e444c7805")})
    o = steps.order
    for a, b in zip(o, o[1:]):
        d = [y - x for x, y in zip(T[a], T[b])]
        if abs(d[0]) > .012 * T[a][0] or abs(d[2]) > 1.5: print(f"  {b} instr {d[0]:+6.0f} locks {d[2]:+6.1f} cycles {d[1]:+6.0f}  {steps.subj[b]}")
