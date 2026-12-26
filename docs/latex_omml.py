"""Chuyển tập con LaTeX dùng trong báo cáo sang công thức gốc của Word (OMML)."""
import re

from docx.oxml import parse_xml

NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
SYMBOL = {
    "alpha": "α", "delta": "δ", "mu": "μ", "pi": "π", "rho": "ρ", "varphi": "φ", "Sigma": "Σ", "top": "⊤", "mid": "∣", "in": "∈", "times": "×",
    "cap": "∩", "varnothing": "∅", "ldots": "…", "geq": "≥", "leq": "≤", "cdot": "·", "neq": "≠", "approx": "≈", "to": "→",
    ",": "\u2009", " ": " ", "quad": "\u2003", "lceil": "⌈", "rceil": "⌉", "{": "{", "}": "}",
}
NARY = {"sum": "∑", "bigcup": "⋃", "prod": "∏"}
LIMIT = {"max", "min"}
FUNC = {"log", "exp"}
STOP = {"=", "+", ",", "\\quad", "\\right", "}", "\\mid"}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run(s, style=None):
    """style: None là nghiêng toán học, 'p' là đứng, 'b' là đậm, 'nor' là chữ thường."""
    pr = {None: "", "p": '<m:rPr><m:sty m:val="p"/></m:rPr>', "b": '<m:rPr><m:sty m:val="b"/></m:rPr>', "nor": "<m:rPr><m:nor/></m:rPr>",
          "scr": '<m:rPr><m:scr m:val="script"/><m:sty m:val="p"/></m:rPr>'}[style]
    return f'<m:r>{pr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{esc(s)}</m:t></m:r>'


class Parser:
    def __init__(self, tex):
        tex = tex.replace("{,}", "\u201a")  # dấu phẩy thập phân
        self.t = re.findall(r"\\[A-Za-z]+|\\.|[^\s\\]", tex) if "\\text{" not in tex else self._with_text(tex)
        self.i = 0

    @staticmethod
    def _with_text(tex):
        out = []
        for k, part in enumerate(re.split(r"\\text\{([^}]*)\}", tex)):
            out += [("text", part)] if k % 2 else re.findall(r"\\[A-Za-z]+|\\.|[^\s\\]", part)
        return out

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def group(self):
        """Nội dung trong {...} hoặc một phần tử đơn."""
        if self.peek() == "{":
            self.next()
            s = self.seq({"}"})
            assert self.next() == "}"
            return s
        return self.atom()

    def raw_group(self):
        assert self.next() == "{"
        s = ""
        while self.peek() != "}":
            s += self.next()
        self.next()
        return s

    def seq(self, stop):
        out = ""
        while self.peek() is not None and self.peek() not in stop:
            out += self.scripted()
        return out

    def scripts(self):
        sub = sup = None
        while self.peek() in ("_", "^"):
            if self.next() == "_":
                sub = self.group()
            else:
                sup = self.group()
        return sub, sup

    def operand(self):
        return self.seq(STOP)

    def scripted(self):
        tok = self.peek()
        name = tok[1:] if isinstance(tok, str) and tok.startswith("\\") else None
        if name in NARY:
            self.next()
            sub, sup = self.scripts()
            hide = ("" if sub else '<m:subHide m:val="1"/>') + ("" if sup else '<m:supHide m:val="1"/>')
            return (f'<m:nary><m:naryPr><m:chr m:val="{NARY[name]}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
                    f"<m:sub>{sub or ''}</m:sub><m:sup>{sup or ''}</m:sup><m:e>{self.operand()}</m:e></m:nary>")
        if name in LIMIT:
            self.next()
            sub, _ = self.scripts()
            fn = run(name, "p")
            fn = f"<m:limLow><m:e>{fn}</m:e><m:lim>{sub}</m:lim></m:limLow>" if sub else fn
            return f"<m:func><m:fName>{fn}</m:fName><m:e>{self.scripted()}</m:e></m:func>"
        if name in FUNC:
            self.next()
            return f"<m:func><m:fName>{run(name, 'p')}</m:fName><m:e>{self.scripted()}</m:e></m:func>"
        base = self.atom()
        sub, sup = self.scripts()
        if sub and sup:
            return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sub:
            return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        if sup:
            return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        return base

    def fence(self, left, right, body):
        return f'<m:d><m:dPr><m:begChr m:val="{left}"/><m:endChr m:val="{right}"/></m:dPr><m:e>{body}</m:e></m:d>'

    def atom(self):
        tok = self.next()
        if isinstance(tok, tuple):
            return run(tok[1], "nor")
        if tok == "(":
            body = self.seq({")"})
            self.next()
            return self.fence("(", ")", body)
        if not tok.startswith("\\"):
            if tok.isdigit():  # gộp số nhiều chữ số và số thập phân
                while self.peek() and isinstance(self.peek(), str) and re.fullmatch(r"[0-9.\u201a]", self.peek()):
                    tok += self.next()
                return run(tok.replace("\u201a", ","), "p")
            return run({"-": "−", "*": "∗"}.get(tok, tok))
        name = tok[1:]
        if name == "frac":
            a, b = self.group(), self.group()
            return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
        if name == "left":
            ch = lambda: (lambda t: SYMBOL.get(t[1:], t) if t.startswith("\\") else t)(self.next())
            left = ch()
            body = self.seq({"\\right"})
            self.next()
            return self.fence(left, ch(), body)
        if name == "hat":
            return f'<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>{self.group()}</m:e></m:acc>'
        if name in ("mathrm", "mathbf", "mathcal"):
            return run(self.raw_group(), {"mathrm": "p", "mathbf": "b", "mathcal": "scr"}[name])
        if name in SYMBOL:
            return run(SYMBOL[name], "p" if name in ("Sigma", ",", "quad", " ") else None)
        raise ValueError(f"Chưa hỗ trợ lệnh LaTeX: \\{name}")


def body(tex):
    p = Parser(tex)
    out = p.seq(set())
    assert p.i == len(p.t), f"Công thức chưa đọc hết: {tex}"
    return out


def inline(tex):
    return parse_xml(f"<m:oMath {NS}>{body(tex)}</m:oMath>")


def display(tex, number=None):
    """Công thức một dòng; số thứ tự nằm sát lề phải bằng cơ chế '#' của Word."""
    inner = body(tex)
    if number:
        inner = (f'<m:eqArr><m:eqArrPr><m:maxDist m:val="1"/></m:eqArrPr><m:e>{inner}{run("#")}'
                 f'<m:d><m:e>{run(number, "p")}</m:e></m:d></m:e></m:eqArr>')
    return parse_xml(f"<m:oMathPara {NS}><m:oMath>{inner}</m:oMath></m:oMathPara>")
