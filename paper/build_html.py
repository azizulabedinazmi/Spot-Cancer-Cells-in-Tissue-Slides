"""Build paper/index.html, a responsive web version of main.tex, with the same numbers as the PDF.

    python paper/build_html.py

Handles the LaTeX subset this paper uses: sections, paragraphs, itemize, figures, tables (booktabs), equations
(rendered by MathJax), \\res{} numbers from generated/numbers.tex, natbib citations from references.bib, and
\\cref/\\Cref cross-references. Anything it does not understand is reported, so nothing is dropped silently.
"""

import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/azizulabedinazmi/Spot-Cancer-Cells-in-Tissue-Slides"
LEFTOVER = set()


# ---------------------------------------------------------------- inputs
def numbers():
    t = (HERE / "generated" / "numbers.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", t))


def bib():
    t = (HERE / "references.bib").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", t, re.S):
        fields = dict((k.lower(), v.strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*$", m.group(3), re.M | re.S))
        out[m.group(2).strip()] = fields
    return out


def strip_braces(s):
    return re.sub(r"[{}]", "", s)


def surnames(author):
    names = [a.strip() for a in author.split(" and ")]
    out = []
    for n in names:
        n = strip_braces(n)
        out.append(n.split(",")[0].strip() if "," in n else n.split()[-1] if n != "others" else "others")
    return out


def cite_label(e):
    s = [x for x in surnames(e.get("author", "Anon")) if x != "others"]
    n = len(surnames(e.get("author", "")))
    who = s[0] if n == 1 else f"{s[0]} and {s[1]}" if n == 2 else f"{s[0]} et al."
    return who, e.get("year", "")


def bib_entry_html(key, e):
    authors = strip_braces(e.get("author", "")).replace(" and others", " et al.")
    parts = [a.strip() for a in authors.split(" and ")]
    authors = ", ".join(" ".join(reversed([x.strip() for x in p.split(",", 1)])) if "," in p else p for p in parts)
    title = strip_braces(e.get("title", ""))
    venue = strip_braces(e.get("journal", e.get("booktitle", "")))
    for f in ("volume", "number", "pages"):
        if f in e:
            venue += {"volume": f" {e[f]}", "number": f"({e[f]})", "pages": f":{e[f].replace('--', '-')}"}[f]
    link = ""
    if "doi" in e:
        link = f'https://doi.org/{e["doi"]}'
    elif "eprint" in e:
        link = f'https://arxiv.org/abs/{e["eprint"]}'
    elif "url" in e:
        link = e["url"]
    elif "howpublished" in e:
        m = re.search(r"\\url\{(.*?)\}", e["howpublished"])
        link = m.group(1) if m else ""
    note = strip_braces(e.get("note", ""))
    s = f"<span class='ra'>{html.escape(authors)}</span> ({e.get('year', '')}). <span class='rt'>{html.escape(title)}</span>."
    if venue:
        s += f" <em>{html.escape(venue)}</em>."
    if note:
        s += f" {html.escape(note)}."
    if link:
        s += f' <a href="{html.escape(link)}">{html.escape(link.replace("https://", ""))}</a>'
    return f'<li id="ref-{key}">{s}</li>'


# ---------------------------------------------------------------- tex helpers
def arg(s, i):
    """Return (content, end) of the brace group starting at s[i] == '{'."""
    assert s[i] == "{", s[i:i + 40]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces")


def sub_cmd(s, name, fn, nargs=1, opt=False):
    """Replace \\name[opt]{a}{b}... by fn(*args) everywhere (innermost-safe by repeated passes)."""
    pat = re.compile(r"\\" + name + r"(?![A-Za-z])")
    while True:
        m = pat.search(s)
        if not m:
            return s
        i = m.end()
        o = None
        if opt and i < len(s) and s[i] == "[":
            k = s.index("]", i)
            o, i = s[i + 1:k], k + 1
        args = []
        for _ in range(nargs):
            while s[i] in " \t\n":
                i += 1
            a, i = arg(s, i)
            args.append(a)
        rep = fn(*args, o) if opt else fn(*args)
        s = s[:m.start()] + rep + s[i:]


def protect_math(s):
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"\x00M{len(store) - 1}\x00"
    s = re.sub(r"\$[^$]+\$", keep, s)
    return s, store


def restore_math(s, store):
    for i, m in enumerate(store):
        body = html.escape(m[1:-1], quote=False)
        s = s.replace(f"\x00M{i}\x00", f"\\({body}\\)")
    return s


# ---------------------------------------------------------------- main conversion
def convert():
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    nums, refs = numbers(), bib()
    title = re.search(r"\\title\{(.*?)\}\n", tex).group(1)
    subtitle = re.search(r"\\renewcommand\{\\cssubtitle\}\{(.*?)\}\n", tex).group(1)
    tex = sub_cmd(tex, "csfront", lambda x: x)
    tex = re.sub(r"\\raggedcolumns|\\(begin|end)\{multicols\}(\{2\})?", "", tex)
    body = tex.split("\\maketitle", 1)[1].split("\\end{document}", 1)[0]
    body = re.sub(r"(?<!\\)%.*", "", body)

    # inputs, conditionals, numbers
    def ife(path, yes, no):
        return yes if (HERE / path).exists() else no
    body = sub_cmd(body, "IfFileExists", ife, 3)
    body = sub_cmd(body, "input", lambda p: (HERE / p).read_text(encoding="utf-8"))
    body = sub_cmd(body, "res", lambda k: nums.get(k, f"[{k}]"))

    # labels: number sections, figures, tables, equations in document order
    labels, counters = {}, {"sec": 0, "sub": 0, "fig": 0, "tab": 0, "eq": 0, "app": 0}
    appendix = False
    for m in re.finditer(r"\\(section\*?|subsection|appendix|begin\{figure\*?\}|begin\{table\*?\}|begin\{equation\}|label)(\{([^}]*)\})?", body):
        c, a = m.group(1), m.group(3)
        if c == "appendix":
            appendix = True
        elif c == "section":
            if appendix:
                counters["app"] += 1
                last = ("Appendix", chr(64 + counters["app"]))
            else:
                counters["sec"] += 1
                counters["sub"] = 0
                last = ("Section", str(counters["sec"]))
        elif c == "subsection":
            counters["sub"] += 1
            last = ("Section", f"{counters['sec']}.{counters['sub']}")
        elif c.startswith("begin{figure"):
            counters["fig"] += 1
            last = ("Figure", str(counters["fig"]))
        elif c.startswith("begin{table"):
            counters["tab"] += 1
            last = ("Table", str(counters["tab"]))
        elif c.startswith("begin{equation"):
            counters["eq"] += 1
            last = ("Equation", str(counters["eq"]))
        elif c == "label":
            labels[a] = last

    def ref(keys, cap=False):
        out = []
        for k in keys.split(","):
            kind, n = labels.get(k.strip(), ("?", "?"))
            word = kind if cap or out == [] else kind.lower()
            out.append(f'<a class="xref" href="#{k.strip()}">{word if cap else kind.lower()} {n}</a>')
        return ", ".join(out)
    body = sub_cmd(body, "Cref", lambda k: ref(k, True))
    body = sub_cmd(body, "cref", lambda k: ref(k))
    # numbered like unsrtnat: in order of first citation anywhere in the text
    cited = []
    for m in re.finditer(r"\\cite[pt]\{([^}]*)\}", body):
        for k in [x.strip() for x in m.group(1).split(",")]:
            if k not in cited:
                cited.append(k)
    num = {k: i + 1 for i, k in enumerate(cited)}

    def cite(keys, paren):
        ks = [x.strip() for x in keys.split(",")]
        links = ", ".join(f'<a class="cite" href="#ref-{k}">{num[k]}</a>' for k in sorted(ks, key=num.get))
        if paren:
            return f"[{links}]"
        return ", ".join(f'{html.escape(cite_label(refs[k])[0])} [<a class="cite" href="#ref-{k}">{num[k]}</a>]' for k in ks)
    body = sub_cmd(body, "citep", lambda k: cite(k, True))
    body = sub_cmd(body, "citet", lambda k: cite(k, False))

    # equations (before math protection)
    def eq(m):
        k = re.search(r"\\label\{([^}]*)\}", m.group(1))
        n = counters_eq.pop(0)
        inner = re.sub(r"\\label\{[^}]*\}", "", m.group(1)).strip()
        return f'<div class="eq"{f" id={k.group(1)}" if k else ""}>\\[{html.escape(inner, quote=False)}\\]<span class="eqn">({n})</span></div>'
    counters_eq = list(range(1, counters["eq"] + 1))
    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eq, body, flags=re.S)

    body, math = protect_math(body)

    # tables
    def tabular(m):
        rows = [r.strip() for r in re.split(r"\\\\", m.group(2))]
        out, head = [], True
        for r in rows:
            r = r.replace("\\toprule", "").replace("\\bottomrule", "").strip()
            if not r:
                continue
            is_mid = "\\midrule" in r
            r = r.replace("\\midrule", "").strip()
            if is_mid:
                head = False
            if not r:
                continue
            cells = [c.strip() for c in r.split("&")]
            tag = "th" if head else "td"
            out.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        thead = out[:1]
        return f'<div class="tablewrap"><table><thead>{"".join(thead)}</thead><tbody>{"".join(out[1:])}</tbody></table></div>'
    body = re.sub(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", tabular, body, flags=re.S)

    def floatenv(kind):
        def f(m):
            b = m.group(1)
            lab = re.search(r"\\label\{([^}]*)\}", b)
            cap_i = b.find("\\caption")
            cap, end = arg(b, cap_i + len("\\caption"))
            b = b[:cap_i] + b[end:]
            b = re.sub(r"\\label\{[^}]*\}|\\centering|\\small", "", b)
            name, n = labels[lab.group(1)]
            capt = f'<figcaption><span class="fl">{name} {n}.</span> {cap}</figcaption>'
            ident = f' id="{lab.group(1)}"'
            if kind == "figure":
                img = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", b).group(2)
                png = "../figures/" + Path(img).stem + ".png"
                return (f'<figure class="fig"{ident}><a href="{png}"><img src="{png}" loading="lazy" '
                        f'alt="{html.escape(re.sub(chr(60) + "[^>]+>", "", cap)[:160])}"></a>{capt}</figure>')
            return f'<figure class="tab"{ident}>{capt}{b.strip()}</figure>'
        return f
    body = re.sub(r"\\begin\{figure\*?\}\[[^\]]*\](.*?)\\end\{figure\*?\}", floatenv("figure"), body, flags=re.S)
    body = re.sub(r"\\begin\{table\*?\}\[[^\]]*\](.*?)\\end\{table\*?\}", floatenv("table"), body, flags=re.S)

    # boxes, lists
    body = body.replace("\\begin{csabstract}", '<section class="abstract" id="abstract"><h2>Abstract</h2><p>')
    body = body.replace("\\end{csabstract}", "</p></section>")
    body = body.replace("\\begin{csfindings}", '<aside class="findings"><h2>Key findings</h2>').replace("\\end{csfindings}", "</aside>")
    body = re.sub(r"\\begin\{itemize\}(\\setlength\\itemsep\{[^}]*\})?", "<ul>", body)
    body = body.replace("\\end{itemize}", "</ul>")
    body = re.sub(r"\\item\s+", "<li>", body)
    body = sub_cmd(body, "keywords", lambda k: '<p class="kw">' + "".join(
        f"<span>{w.strip()}</span>" for w in k.split("\\and")) + "</p>")

    # sections
    toc = []
    sec_n = {"sec": 0, "sub": 0, "app": 0}
    appendix = [False]

    def section(m):
        star, kind, text = m.group(1) == "*", m.group(0)[1:].split("{")[0].rstrip("*"), m.group(2)
        if kind == "section":
            if star:
                num = ""
            elif appendix[0]:
                sec_n["app"] += 1
                num = f"{chr(64 + sec_n['app'])}"
            else:
                sec_n["sec"] += 1
                sec_n["sub"] = 0
                num = str(sec_n["sec"])
            sid = "s-" + re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
            toc.append((num, text, sid, 1))
            return f'<h2 id="{sid}"><span class="num">{num}</span>{text}</h2>'
        sec_n["sub"] += 1
        num = f"{sec_n['sec']}.{sec_n['sub']}"
        sid = "s-" + num.replace(".", "-")
        toc.append((num, text, sid, 2))
        return f'<h3 id="{sid}"><span class="num">{num}</span>{text}</h3>'

    def walk(s):
        out, pos = [], 0
        for m in re.finditer(r"\\appendix|\\(?:sub)?section(\*?)\{([^}]*)\}", s):
            out.append(s[pos:m.start()])
            if m.group(0) == "\\appendix":
                appendix[0] = True
                out.append("")
            else:
                out.append(section(m))
            pos = m.end()
        out.append(s[pos:])
        return "".join(out)
    body = walk(body)
    body = sub_cmd(body, "paragraph", lambda t: f'<strong class="runin">{t}</strong> ')
    body = re.sub(r"\\label\{([^}]*)\}", lambda m: f'<span id="{m.group(1)}"></span>', body)

    # bibliography
    reflist = "".join(bib_entry_html(k, refs[k]) for k in cited)
    body = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}",
                  f'<h2 id="s-references"><span class="num"></span>References</h2><ol class="refs">{reflist}</ol>', body)
    toc.insert(-1, ("", "References", "s-references", 1))

    # inline formatting
    body = sub_cmd(body, "href", lambda u, t: f'<a href="{u}">{t}</a>', 2)
    body = sub_cmd(body, "url", lambda u: f'<a href="{u}">{u}</a>')
    for name, tag in (("textbf", "strong"), ("emph", "em"), ("textit", "em"), ("texttt", "code")):
        body = sub_cmd(body, name, lambda t, tag=tag: f"<{tag}>{t}</{tag}>")
    reps = [("\\_", "_"), ("\\%", "%"), ("\\&", "&amp;"), ("\\,", "&#8239;"), ("~", "&nbsp;"), ("---", "&#8212;"),
            ("--", "&#8211;"), ("``", "&#8220;"), ("''", "&#8221;"), ("\\qquad", " "), ("\\rightarrow", "&#8594;")]
    for a, b in reps:
        body = body.replace(a, b)
    body = body.replace("<results/<run>/", "results/&lt;run&gt;/")
    for m in re.finditer(r"\\[A-Za-z]+", re.sub(r"\\\[.*?\\\]", "", body, flags=re.S)):
        LEFTOVER.add(m.group(0))

    # paragraphs
    blocks = re.split(r"\n\s*\n", body)
    out = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if re.match(r"<(h2|h3|figure|div|ul|ol|aside|section|p )", b) and not b.startswith("<strong"):
            out.append(b)
        else:
            out.append(f"<p>{b}</p>")
    body = "\n".join(out)
    body = restore_math(body, math)
    return title, subtitle, body, toc


CSS = """
:root{--bg:#ffffff;--fg:#1e293b;--muted:#64748b;--line:#e2e8f0;--card:#f8fafc;--tint:#f0f7fc;--acc:#0369a1;--sky:#38bdf8;
--mag:#c026d3;--amb:#d97706;--navy:#0b1020;--code:#0f172a}
@media (prefers-color-scheme:dark){:root{--bg:#0b1020;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;--card:#111827;
--tint:#0f1b2d;--acc:#38bdf8;--code:#e2e8f0}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.7 "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
-webkit-font-smoothing:antialiased}
h1,h2,h3,.sans,figcaption,nav,.kw,th,td,.findings,.hero{font-family:"Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
.hero{background:radial-gradient(1200px 400px at 85% -10%,#1e3a8a55,transparent),var(--navy);color:#fff;padding:56px 20px 40px;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;left:0;right:0;bottom:0;height:5px;background:linear-gradient(90deg,var(--sky) 0 66%,var(--mag) 66% 88%,var(--amb) 88%)}
.hero .in{max-width:1180px;margin:0 auto}
.hero .tag{color:var(--sky);font-weight:700;letter-spacing:.12em;font-size:13px;text-transform:uppercase}
.hero h1{font-size:clamp(28px,4.4vw,46px);line-height:1.15;margin:12px 0 14px;max-width:950px;letter-spacing:-.01em}
.hero .sub{color:#bae6fd;font-size:clamp(16px,2vw,19px);max-width:820px;margin:0 0 22px}
.hero .meta{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;font-size:15px;color:#cbd5e1}
.btn{display:inline-flex;align-items:center;gap:8px;padding:9px 16px;border-radius:999px;border:1px solid #334155;color:#fff;font-weight:600;font-size:14px}
.btn.p{background:var(--sky);border-color:var(--sky);color:var(--navy)}.btn:hover{text-decoration:none;filter:brightness(1.1)}
.wrap{max-width:1180px;margin:0 auto;padding:0 20px;display:grid;grid-template-columns:240px minmax(0,1fr);gap:48px}
nav.toc{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:28px 0;font-size:14px}
nav.toc b{display:block;color:var(--muted);font-size:12px;letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px}
nav.toc a{display:block;color:var(--muted);padding:4px 0 4px 12px;border-left:2px solid var(--line);line-height:1.35}
nav.toc a.l2{padding-left:24px;font-size:13px}nav.toc a.on{color:var(--acc);border-left-color:var(--acc);font-weight:600}
main{padding:28px 0 80px;max-width:780px}
h2{font-size:28px;line-height:1.25;margin:56px 0 14px;padding-bottom:8px;border-bottom:2px solid var(--sky)}
h3{font-size:21px;margin:36px 0 10px}
.num{color:var(--acc);margin-right:12px;font-variant-numeric:tabular-nums}
.runin{font-family:"Segoe UI",system-ui,sans-serif;color:var(--acc)}
.abstract{background:var(--tint);border-left:4px solid var(--acc);border-radius:6px;padding:6px 24px 14px;margin-top:8px}
.abstract h2{border:0;margin:14px 0 4px;font-size:15px;letter-spacing:.12em;text-transform:uppercase;color:var(--acc)}
.kw{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}
.kw span{font-size:13px;padding:3px 12px;border-radius:999px;background:var(--card);border:1px solid var(--line);color:var(--muted)}
.findings{border:1px solid var(--sky);border-radius:10px;padding:4px 22px 10px;margin:22px 0;background:linear-gradient(180deg,#38bdf814,transparent)}
.findings h2{border:0;font-size:18px;margin:14px 0 4px}.findings ul{padding-left:20px;font-size:16px}
.findings li{margin:6px 0}
ul{padding-left:22px}li{margin:6px 0}
figure{margin:30px 0}figure.fig img{width:100%;height:auto;border-radius:8px;background:#fff;border:1px solid var(--line)}
figcaption{font-size:14.5px;color:var(--muted);line-height:1.55;margin-top:10px}figure.tab figcaption{margin:0 0 10px}
.fl{font-weight:700;color:var(--acc)}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:14.5px;font-variant-numeric:tabular-nums}
th{background:var(--card);text-align:left;font-weight:600}th,td{padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
td:not(:first-child),th:not(:first-child){text-align:right}tr:last-child td{border-bottom:0}tbody tr:hover{background:var(--tint)}
.eq{position:relative;overflow-x:auto;margin:18px 0;padding:6px 48px 6px 0}.eqn{position:absolute;right:0;top:50%;transform:translateY(-50%);color:var(--muted);font-size:15px}
code{font:14px/1.4 ui-monospace,Consolas,monospace;background:var(--card);border:1px solid var(--line);padding:1px 5px;border-radius:4px;color:var(--code);word-break:break-word}
.cite{white-space:nowrap}
ol.refs{font-size:15px;line-height:1.55;list-style:none;padding:0;counter-reset:r}
ol.refs li{position:relative;padding-left:44px;margin:0 0 9px;overflow-wrap:anywhere;counter-increment:r}
ol.refs li:before{content:"[" counter(r) "]";position:absolute;left:0;width:36px;text-align:right;color:var(--acc);font-weight:600}
.rt{font-weight:600}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:14px;padding:26px 20px 50px;text-align:center}
.top{position:fixed;right:18px;bottom:18px;width:44px;height:44px;border-radius:50%;background:var(--acc);color:#fff;
display:grid;place-items:center;font:700 20px/1 system-ui;opacity:0;pointer-events:none;transition:opacity .2s}
.top.show{opacity:.9;pointer-events:auto}
.wrap>*{min-width:0}
@media (max-width:980px){.wrap{grid-template-columns:minmax(0,1fr);gap:0}nav.toc{position:static;max-height:none;padding:18px 0 0}
nav.toc details{border:1px solid var(--line);border-radius:8px;padding:10px 14px}nav.toc summary{cursor:pointer;font-weight:600}}
@media (min-width:981px){nav.toc summary{display:none}nav.toc details>div{display:block}}
@media (max-width:600px){body{font-size:16px}h2{font-size:23px;margin-top:44px}h3{font-size:19px}.hero{padding:40px 18px 30px}
.wrap{padding:0 16px}.abstract{padding:4px 16px 10px}.findings{padding:4px 16px 8px}}
@media print{nav.toc,.top,.hero .btn{display:none}.wrap{display:block}.hero{background:#0b1020;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

JS = """
const links=[...document.querySelectorAll('nav.toc a')];const map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){links.forEach(l=>l.classList.remove('on'));
const a=map.get(e.target.id);if(a)a.classList.add('on')}})},{rootMargin:'0px 0px -75% 0px'});
document.querySelectorAll('main h2[id],main h3[id]').forEach(h=>obs.observe(h));
const up=document.querySelector('.top');addEventListener('scroll',()=>up.classList.toggle('show',scrollY>900));
const d=document.querySelector('nav.toc details'),mq=matchMedia('(min-width:981px)');
const sync=()=>{d.open=mq.matches};sync();mq.addEventListener('change',sync);
links.forEach(a=>a.addEventListener('click',()=>{if(!mq.matches)d.open=false}));
"""


def page(title, subtitle, body, toc):
    items = "".join(f'<a class="l{lvl}" href="#{sid}">{(num + " ") if num else ""}{t}</a>' for num, t, sid, lvl in toc)
    plain = re.sub(r"<[^>]+>", "", title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{plain}</title>
<meta name="description" content="{html.escape(subtitle)}">
<meta name="author" content="Azizul Abedin Azmi">
<style>{CSS}</style>
<script>window.MathJax={{tex:{{inlineMath:[['\\\\(','\\\\)']]}},chtml:{{scale:0.95}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head>
<body>
<header class="hero"><div class="in">
<div class="tag">Preprint &middot; PatchCamelyon &middot; explainability</div>
<h1>{title}</h1>
<p class="sub">{subtitle}</p>
<div class="meta">
<a href="https://orcid.org/0009-0003-5269-6900" style="color:#fff;font-weight:600">Azizul Abedin Azmi</a>
<span>Independent Researcher, Dhaka, Bangladesh</span>
<a class="btn p" href="cancerspot_paper.pdf">PDF</a>
<a class="btn" href="{REPO}">Code</a>
<a class="btn" href="{REPO}/tree/main/notebooks">Notebooks</a>
</div></div></header>
<div class="wrap">
<nav class="toc"><details open><summary>Contents</summary><div><b>Contents</b>{items}</div></details></nav>
<main>
{body}
</main>
</div>
<footer>Every number on this page is generated from the repository's <code>results/</code> by
<code>scripts/make_paper_numbers.py</code>; this page is built from <code>paper/main.tex</code> by
<code>paper/build_html.py</code>. Code under the MIT licence.</footer>
<a class="top" href="#" aria-label="Back to top">&#8593;</a>
<script>(()=>{{{JS}}})();</script>
</body>
</html>
"""


if __name__ == "__main__":
    t, sub, body, toc = convert()
    (HERE / "index.html").write_text(page(t, sub, body, toc), encoding="utf-8")
    print("wrote paper/index.html", round(len(body) / 1e3), "kB of body")
    if LEFTOVER:
        print("unhandled commands:", sorted(LEFTOVER))
        sys.exit(1)
