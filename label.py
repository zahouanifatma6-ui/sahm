import sys, termios, tty, pandas as pd
P = "data/labels/member1.csv"
d = pd.read_csv(P, sep=None, engine="python", encoding="utf-8-sig")
d["label"] = d.label.astype(object)
KEYS = {"g": "positive", "b": "negative", "m": "neutral", "s": "skip"}
todo = list(d.index[d.label.isna() & d.ticker.notna()
                    & ~d.title.str.contains("tunindex|indice", case=False, na=False)])

def key():
    old = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        return sys.stdin.read(1).lower()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)

print("g=good b=bad m=middle s=skip | z=back t=text q=quit")
pos = 0
while pos < len(todo):
    i = todo[pos]
    done = d.label.isin(["positive", "negative", "neutral"]).sum()
    print(f"\n[{done}] {d.ticker[i]}: {d.title[i]}")
    k = key()
    while k not in KEYS and k not in "zq":
        if k == "t":
            print(str(d.text[i])[:600])
        k = key()
    if k == "q":
        break
    if k == "z":
        pos = max(pos - 1, 0)
        continue
    d.loc[i, "label"] = KEYS[k]
    print("  ->", KEYS[k])
    d.to_csv(P, index=False, encoding="utf-8-sig")
    pos += 1
