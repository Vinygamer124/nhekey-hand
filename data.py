"""Glyphs for every handwriting language. Strokes are arrays in roughly 0..1, y pointing down."""
import json, pathlib, re, urllib.request
import numpy as np

HANZI = "https://raw.githubusercontent.com/skishore/makemeahanzi/master/graphics.txt"
ZH, JA, KO = 1, 2, 4

def chinese(path):
    if not path.exists():
        print("download", HANZI); urllib.request.urlretrieve(HANZI, path)
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        yield d["character"], [np.array([(x, 900 - y) for x, y in s], np.float32) / 1000 for s in d["medians"]]

def path_points(d):
    """SVG path (M L C S, both cases) to a polyline."""
    tokens = re.findall(r"[A-Za-z]|-?(?:\d*\.\d+|\d+)", d)
    pts, i, cmd, cur, ctrl = [], 0, "", np.zeros(2), None
    while i < len(tokens):
        if tokens[i].isalpha(): cmd = tokens[i]; i += 1
        kind = cmd.upper()
        count = {"M": 2, "L": 2, "C": 6, "S": 4}[kind]
        v = np.array(tokens[i:i + count], float).reshape(-1, 2); i += count
        if cmd.islower(): v = v + cur
        if kind in "ML":
            cur, ctrl = v[0], None; pts.append(cur); cmd = "l" if cmd == "m" else "L" if cmd == "M" else cmd
        else:
            if kind == "S": v = np.vstack([2 * cur - ctrl if ctrl is not None else cur, v])
            for t in (.25, .5, .75, 1):
                pts.append((1-t)**3*cur + 3*(1-t)**2*t*v[0] + 3*(1-t)*t*t*v[1] + t**3*v[2])
            ctrl, cur = v[1], v[2]
    return np.array(pts, np.float32) / 109

def japanese(folder):
    for f in sorted(pathlib.Path(folder).glob("*.svg")):
        if not re.fullmatch("[0-9a-f]{5}", f.stem): continue
        code = int(f.stem, 16)
        if not (0x3041 <= code <= 0x30FC or 0x4E00 <= code <= 0x9FFF or code == 0x3005): continue
        strokes = [path_points(d) for d in re.findall(r'<path [^>]*\bd="([^"]+)"', f.read_text(encoding="utf-8"))]
        if strokes: yield chr(code), strokes

# Hangul has no open stroke data, so syllables are built from hand-made jamo drawn in a unit box.
def P(*v): return np.array(v, np.float32).reshape(-1, 2)
RING = P(*[c for a in np.linspace(-1.57, 4.72, 13) for c in (.5 + .42*np.cos(a), .5 + .42*np.sin(a))])
def H(y, a=.05, b=.95): return P(a, y, b, y)
def V(x, a=.05, b=.95): return P(x, a, x, b)
G_ = [P(.1,.15,.85,.15,.75,.9)]
N_ = [P(.15,.1,.15,.85,.9,.85)]
D_ = [H(.15,.15,.85), P(.15,.15,.15,.85,.9,.85)]
R_ = [P(.15,.1,.85,.1,.85,.48), H(.48,.15,.85), P(.15,.48,.15,.88,.9,.88)]
M_ = [V(.15,.15,.85), P(.15,.15,.85,.15,.85,.85), H(.85,.15,.85)]
B_ = [V(.18), V(.82), H(.5,.18,.82), H(.9,.18,.82)]
S_ = [P(.5,.1,.35,.5,.08,.9), P(.48,.4,.9,.9)]
J_ = [P(.12,.18,.85,.18,.45,.6,.08,.9), P(.48,.55,.9,.9)]
CH_ = [H(.05,.35,.65), P(.12,.3,.85,.3,.45,.65,.08,.95), P(.48,.62,.9,.95)]
K_ = [P(.1,.12,.85,.12,.75,.92), H(.5,.15,.8)]
T_ = [H(.12,.15,.85), H(.5,.15,.8), P(.15,.12,.15,.88,.9,.88)]
PH_ = [H(.15), P(.32,.15,.36,.85), P(.68,.15,.64,.85), H(.85)]
HH_ = [H(.05,.35,.65), H(.28,.08,.92), RING * (.7,.55) + (.15,.42)]
def fit(strokes, x0, y0, x1, y1): return [s * (x1-x0, y1-y0) + (x0, y0) for s in strokes]
def pair(a, b): return fit(a, 0, 0, .46, 1) + fit(b, .54, 0, 1, 1)
CONS = {"ㄱ":G_,"ㄴ":N_,"ㄷ":D_,"ㄹ":R_,"ㅁ":M_,"ㅂ":B_,"ㅅ":S_,"ㅇ":[RING],"ㅈ":J_,"ㅊ":CH_,"ㅋ":K_,"ㅌ":T_,"ㅍ":PH_,"ㅎ":HH_}
for two in ("ㄲㄱㄱ","ㄸㄷㄷ","ㅃㅂㅂ","ㅆㅅㅅ","ㅉㅈㅈ","ㄳㄱㅅ","ㄵㄴㅈ","ㄶㄴㅎ","ㄺㄹㄱ","ㄻㄹㅁ","ㄼㄹㅂ","ㄽㄹㅅ","ㄾㄹㅌ","ㄿㄹㅍ","ㅀㄹㅎ","ㅄㅂㅅ"):
    CONS[two[0]] = pair(CONS[two[1]], CONS[two[2]])
TALL = {"ㅏ":[V(.35),H(.5,.35,.85)], "ㅑ":[V(.35),H(.35,.35,.85),H(.62,.35,.85)],
        "ㅓ":[H(.5,.1,.6),V(.6)], "ㅕ":[H(.35,.1,.6),H(.62,.1,.6),V(.6)], "ㅣ":[V(.5)]}
for new, base in zip("ㅐㅒㅔㅖ", "ㅏㅑㅓㅕ"):
    TALL[new] = fit(TALL[base], 0, 0, .65, 1) + [V(.85)]
WIDE = {"ㅗ":[V(.5,.1,.65),H(.65)], "ㅛ":[V(.33,.1,.65),V(.67,.1,.65),H(.65)],
        "ㅜ":[H(.3),V(.5,.3,.95)], "ㅠ":[H(.3),V(.33,.3,.95),V(.67,.3,.95)], "ㅡ":[H(.5)]}
MIXED = {"ㅘ":"ㅗㅏ","ㅙ":"ㅗㅐ","ㅚ":"ㅗㅣ","ㅝ":"ㅜㅓ","ㅞ":"ㅜㅔ","ㅟ":"ㅜㅣ","ㅢ":"ㅡㅣ"}
LEAD = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWEL = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
TAIL = ["", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"]

def hangul(index, rng):
    """Syllable U+AC00+index, with the block proportions shaken a little."""
    l, rest = divmod(index, 21 * 28); v, t = divmod(rest, 28)
    lead, vowel, tail = CONS[LEAD[l]], VOWEL[v], TAIL[t]
    low = .58 + rng.normal(0, .025) if tail else 1.0
    cut = .55 + rng.normal(0, .03)
    def box(s, x0, y0, x1, y1):
        j = rng.normal(0, .015, 4)
        return fit(s, x0+j[0], y0*low+j[1], x1+j[2], y1*low+j[3])
    if vowel in TALL:
        out = box(lead, .05, .12, cut, .88) + box(TALL[vowel], cut+.05, 0, .98, 1)
    elif vowel in WIDE:
        out = box(lead, .2, .02, .8, cut) + box(WIDE[vowel], .03, cut+.03, .97, .98)
    else:
        a, b = MIXED[vowel]
        out = box(lead, .08, .04, .58, .52) + box(WIDE[a], .03, .56, .68, .92) + box(TALL[b], .66, 0, .98, 1)
    if tail:
        out += fit(CONS[tail], .18, low + .05 + rng.normal(0, .015), .82, .98)
    return [s.astype(np.float32) for s in out]

def load(hanzi_path, kanjivg, limit=0):
    """chars, variants per char (stroke lists, or a Hangul index), language mask per char."""
    table = {}
    def add(c, glyph, mask):
        entry = table.setdefault(c, [[], 0]); entry[0].append(glyph); entry[1] |= mask
    for n, (c, g) in enumerate(chinese(hanzi_path)):
        if limit and n >= limit: break
        add(c, g, ZH)
    n = 0
    if kanjivg:
        for n, (c, g) in enumerate(japanese(kanjivg), 1):
            add(c, g, JA)
            if limit and n >= limit: break
        assert n, f"no KanjiVG files in {kanjivg}"
    for i in range(min(11172, limit or 11172)):
        add(chr(0xAC00 + i), i, KO)
    chars = list(table)
    return chars, [table[c][0] for c in chars], np.array([table[c][1] for c in chars], np.uint8)
