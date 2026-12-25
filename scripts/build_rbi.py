"""Downloads the chosen RBI directions and turns them into the files in data/rbi.

    python scripts/build_rbi.py pages        # needs numpy, onnxruntime, tokenizers and snowballstemmer; about 30 min

Pages already in the `pages` folder are not downloaded again. RBI allows accurate reproduction if it is named as the
source: https://rbi.org.in/Scripts/Disclaimer.aspx
Left out: directions that start on 1 April 2027 (13399, 13400, 13705, 13729), and 13806, whose page has no text.
"""

import html
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import RBI_PAGE, short  # noqa: E402
from search import DATA, Search, words  # noqa: E402

PAGES = Path(sys.argv[1] if len(sys.argv) > 1 else "pages")
OUT = DATA / "rbi"
IDS = """11060 11322 11500 12799 12108 12156 12616 12870 12896 12898 12920 12926 13136
13138 13139 13140 13141 13143 13144 13145 13146 13147 13148 13149 13150 13151 13152
13153 13154 13155 13156 13157 13158 13159 13160 13161 13162 13163 13164 13165 13166
13271 13319 13360 13361 13362 13374 13442 13443 13502 13522 13526 13637 13639 13640
13641 13642 13643 13644 13645 13723 13751 13752 13761 13762 13769 13794 13807 13808""".split()
SKIP = {"script", "style"}
K1, B = 0.9, 0.5


class Blocks(HTMLParser):
    """Paragraphs and table rows of the direction, in order, as (is_heading, text)."""

    def __init__(s):
        super().__init__(convert_charrefs=True)
        s.out = []
        s.buf = []
        s.bold = []
        s.cls = ""
        s.skip = 0
        s.spans = []
        s.row = None
        s.b = 0
        s.sup = None

    def flush(s):
        t = re.sub(r"\s+", " ", "".join(s.buf)).strip()
        if t:
            strong = re.sub(r"\s+", "", "".join(s.bold))
            plain = re.sub(r"\s+", "", re.sub(r"^\(?[\dA-Zivx]{1,6}(?:\.\d+)*[.)]*\s*", "", t))
            s.out.append(
                (
                    "head" in s.cls.split() or (len(strong) > 3 and len(strong) >= len(plain) * 0.95),
                    "footnote" in s.cls,
                    t,
                )
            )
        s.buf, s.bold, s.cls = [], [], ""

    def handle_starttag(s, tag, a):
        a = dict(a)
        c = a.get("class") or ""
        if tag in SKIP:
            s.skip += 1
        elif tag in ("p", "h1", "h2", "h3", "h4", "li", "div") and s.row is None:
            s.flush()
            s.cls = c
        elif tag == "table":
            if s.row is None:
                s.flush()
        elif tag == "tr":
            if s.row is None or not s.row:
                s.flush()
                s.row = []
        elif tag in ("td", "th") and s.row is not None:
            s.row.append("")
        elif tag == "br":
            s.handle_data(" ")
        elif tag == "sup":
            s.sup = ""
        elif tag == "span":
            s.spans.append("head" in c.split())
            s.b += s.spans[-1]
        elif tag in ("b", "strong"):
            s.b += 1

    def handle_endtag(s, tag):
        if tag in SKIP:
            s.skip = max(0, s.skip - 1)
        elif tag == "sup" and s.sup is not None:
            t, s.sup = s.sup, None
            if not re.fullmatch(r"[\s\[\]()*]*\d{0,3}[\s\[\]()*,]*", t):
                s.handle_data(t)  # digits alone are footnote marks
        elif tag == "span" and s.spans:
            s.b -= s.spans.pop()
        elif tag in ("b", "strong"):
            s.b = max(0, s.b - 1)
        elif tag in ("p", "li", "div", "h1", "h2", "h3", "h4") and s.row is None:
            s.flush()
        elif tag == "tr" and s.row is not None:
            t = " | ".join(re.sub(r"\s+", " ", c).strip() for c in s.row if c.strip())
            if t:
                s.out.append((False, False, t))
            s.row = None

    def handle_data(s, d):
        if s.skip:
            return
        if s.sup is not None:
            s.sup += d
            return
        if s.row is not None:
            if s.row:
                s.row[-1] += d
            return
        s.buf.append(d)
        if s.b:
            s.bold.append(d)


def body(path):
    raw = path.read_bytes()
    try:
        h = raw.decode("utf8")
    except UnicodeDecodeError:
        h = raw.decode("cp1252", "replace")
    i = h.find('<tr class="tablecontent2">')
    assert i > 0, path
    h = h[i:]
    h = re.sub(r'^<tr class="tablecontent2">\s*<td>\s*<table[^>]*>\s*<tr>\s*<td>', "", h)
    p = Blocks()
    p.feed(h.split("<!-- content end")[0])
    p.flush()
    return p.out


NUM = re.compile(r"^(?:Para(?:graph)?\s+)?(\d{1,3}[A-Z]{0,2}(?:\.\d{1,3}[A-Z]?)*)\s*[.)]?\s*(?=[^\d.,%/)]|$)")
SUB = re.compile(r"^\((\d{1,2}[A-Z]?)\)\s*")
MAX = 1500


def top(n):
    return int(re.match(r"\d+", n).group())


def clauses(k):
    b = body(PAGES / f"{k}.html")
    end = next(
        (i for i in range(len(b) - 1) if re.fullmatch(r"20\d\d", b[i][2]) and re.fullmatch(r"20\d\d", b[i + 1][2])),
        len(b),
    )
    b = b[:end]
    start = next(
        (i for i, x in enumerate(b) if re.search(r"(?i)in exercise of (the )?powers|exercise of its powers", x[2])),
        None,
    )
    if start is None:
        start = next((i for i, x in enumerate(b) if NUM.match(x[2]) and len(x[2]) > 80), 0)
    out = []
    cur = None
    head = ""
    part = ""
    last = 0

    def close():
        nonlocal cur
        if cur and sum(map(len, cur["t"])) > 25:
            out.append(cur)
        cur = None

    for hd, foot, t in b[start:]:
        if foot or re.match(r"(?i)^(\d+\s*)?(inserted|substituted|deleted|amended|omitted) (vide|by|w\.?e)", t):
            continue
        if re.match(r"(?i)^(annex(ure)?|appendix|schedule|form)\b", t) and len(t) < 160:
            close()
            part = re.sub(r"\s*[-–:].*", "", t)[:24].strip().title()
            head = t
            last = 0
            continue
        if re.match(r"(?i)^(chapter|part|section)\s*[-–—]?\s*[IVXLC\dA-Z]{1,6}\b", t) and len(t) < 160:
            close()
            head = t
            continue
        m = NUM.match(t)
        if (
            m
            and (last <= top(m.group(1)) <= last + 3 or (last == 0 and top(m.group(1)) <= 3))
            and not (top(m.group(1)) == last and "." not in m.group(1) and not re.search("[A-Z]", m.group(1)))
        ):
            close()
            last = top(m.group(1))
            rest = t[m.end() :].strip()
            cur = {"n": m.group(1), "p": part, "h": head if not hd else "", "t": [t]}
            if hd and len(rest) < 200:
                head = rest
            continue
        if hd and len(t) < 200 and not SUB.match(t):
            close()
            head = t
            cur = None
            continue
        if cur is None:
            cur = {
                "n": (out[-1]["n"].rstrip("*") if out and out[-1]["p"] == part else "0") + "*",
                "h": head,
                "p": part,
                "t": [],
            }
        cur["t"].append(t)
    close()
    res = []
    for o in out:
        h = o["h"]
        if re.search(r"(?i)list of (the )?circulars|circulars? (consolidated|repealed|withdrawn)", h):
            continue  # numbers of old circulars, not rules
        pre = (h + "\n") if h and h.lower() not in o["t"][0].lower() else ""
        groups = []
        g = []
        name = o["n"]
        lab = name
        total = sum(map(len, o["t"]))
        for t in o["t"]:
            s = SUB.match(t)
            size = sum(map(len, g))
            if g and ((s and total > MAX and size > 350) or size + len(t) > MAX * 1.25):
                groups.append((lab, g))
                g = []
                lab = name.rstrip("*") + (f"({s.group(1)})" if s else " (continued)")
            while len(t) > MAX * 1.6:  # one very long paragraph: cut at a sentence end
                c = t.rfind(". ", 400, MAX)
                c = c + 1 if c > 0 else MAX
                g.append(t[:c])
                groups.append((lab, g))
                g = []
                lab = name.rstrip("*") + " (continued)"
                t = t[c:].strip()
            g.append(t)
        if g:
            groups.append((lab, g))
        fixed = []
        for l, g in groups:  # 12(3) that also holds (4) and (5) is named 12(3)-(5)
            subs = [SUB.match(t).group(1) for t in g if SUB.match(t)]
            if len(groups) > 1 and subs and l.endswith(f"({subs[0]})") and len(subs) > 1:
                l += f"\u2013({subs[-1]})"
            fixed.append((l, g))
        groups = fixed
        first = o["t"][0] if len(o["t"][0]) < 160 else ""
        for i, (l, g) in enumerate(groups):
            tx = "\n".join(g)
            p = pre if i == 0 else (pre or (first + "\n" if first else ""))
            res.append(
                [k, (o["p"] + ", " if o["p"] else "") + l.replace("0*", "Introduction").replace("*", " (text)"), p + tx]
            )
    return res


def download():
    PAGES.mkdir(exist_ok=True)
    for k in IDS:
        path = PAGES / f"{k}.html"
        if not path.exists():
            request = urllib.request.Request(RBI_PAGE + k, headers={"User-Agent": "rulebook-student-project/1.0"})
            path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
            time.sleep(1)


def title(k):
    raw = (PAGES / f"{k}.html").read_bytes().decode("utf8", "replace")
    found = re.search(r'class="tableheader"[^>]*><b>(.*?)</b>', raw, re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", found.group(1)))).strip()


def collect():
    passages = []
    for k in IDS:
        seen = Counter()
        for doc, clause, text in clauses(k):
            seen[clause] += 1
            passages.append([doc, clause if seen[clause] == 1 else f"{clause} [{seen[clause]}]", text])
    return passages


def keyword_index(texts, stop, stemmer):
    counts = [Counter(words(t, stop, stemmer)) for t in texts]
    vocabulary = sorted({w for c in counts for w in c})
    number = {w: i for i, w in enumerate(vocabulary)}
    col = np.array([number[w] for c in counts for w in c])
    row = np.array([r for r, c in enumerate(counts) for _ in c])
    tf = np.array([n for c in counts for n in c.values()], dtype=float)
    lengths = np.bincount(row, weights=tf, minlength=len(texts))
    df = np.bincount(col, minlength=len(vocabulary))
    idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
    weights = idf[col] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[row] / lengths.mean()))
    order = np.lexsort((row, col))
    np.savez_compressed(
        OUT / "bm25.npz",
        rows=row[order].astype(np.uint16),
        weights=weights[order].astype(np.float32),
        starts=np.concatenate([[0], np.cumsum(df)]).astype(np.uint32),
    )
    (OUT / "bm25_words.txt").write_text("\n".join(vocabulary), encoding="utf-8", newline="\n")


def main():
    download()
    OUT.mkdir(exist_ok=True)
    passages, names = collect(), {k: title(k) for k in IDS}
    # Search sees the document's title too, because a clause often doesn't say what it is about
    texts = [f"{short(names[doc])}. {text}" for doc, _, text in passages]
    base = Search()
    keyword_index(texts, base.stop, base.stemmer)
    vectors = []
    for text in texts:
        ids = np.array([base.tokenizer.encode(text).ids], dtype=np.int64)
        ids = np.concatenate([ids[:, :511], ids[:, -1:]], axis=1) if ids.shape[1] > 512 else ids
        vectors.append(base.model.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0])
    np.save(OUT / "vectors.npy", np.array(vectors, dtype=np.float16))
    for name, value in (("passages", passages), ("documents", names)):
        (OUT / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(len(names), "documents,", len(passages), "clauses")


if __name__ == "__main__":
    main()
