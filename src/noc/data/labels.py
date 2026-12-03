"""Trích nhãn NoC và metadata từ tên file PROVEDIt."""
from pathlib import Path
import re

KIT_ALIASES = {
    "GF": ("GlobalFiler", 29),
    "GGF": ("GlobalFiler", 29),  # typo có thật trong 3 mẫu PROVEDIt (0.09GGF)
    "GLOBALFILER": ("GlobalFiler", 29),
    "IP": ("IdentifilerPlus", 28),
    "IDENTIFILERPLUS": ("IdentifilerPlus", 28),
    "PP16HS": ("PowerPlex16HS", 32),
    "PP16": ("PowerPlex16HS", 32),
    "POWERPLEX16HS": ("PowerPlex16HS", 32),
    "PP6C": ("PowerPlexFusion6C", 29),
    "FUSION6C": ("PowerPlexFusion6C", 29),
    "POWERPLEXFUSION6C": ("PowerPlexFusion6C", 29),
}

_WELL_PREFIX_RE = re.compile(r"^[A-Ha-h]\d{2}[\s_-]+")
_PROJECT_PREFIX_RE = re.compile(r"^(?:RD\d+-\d+|SUDA\d*)[-_]", re.IGNORECASE)
_TPL_KIT_RE = re.compile(
    r"(?P<tpl>\d+(?:\.\d+)?)\s*(?P<kit>PP16HS|PP16|PP6c|Fusion6C|GlobalFiler|IdentifilerPlus|GGF|GF|IP)\b",
    re.IGNORECASE,
)
_CYCLES_RE = re.compile(r"\b(?P<cyc>2[5-9]|3[0-4])\s*(?:cyc|cycles)\b", re.IGNORECASE)
_INHIBITOR_RE = re.compile(r"(?:^|[^A-Za-z])I(?P<vol>\d+)(?:$|[^A-Za-z0-9])")
_UV_RE = re.compile(r"U(?P<val>\d+)")
_SONIC_RE = re.compile(r"S(?P<val>\d+)")
_FRAG_RE = re.compile(r"F(?P<val>\d+)")
_DNASE_RE = re.compile(r"[Md]\d+(?P<lvl>[a-eA-E])(?:$|[^A-Za-z])")


def _sort_donor_key(donor: str):
    return (0, int(donor), donor) if donor.isdigit() else (1, 0, donor)


def _extract_degradation(text: str) -> str:
    m = _UV_RE.search(text)
    if m:
        return f"UV_{m.group('val')}"
    m = _SONIC_RE.search(text)
    if m:
        return f"Sonication_{m.group('val')}"
    m = _FRAG_RE.search(text)
    if m:
        return f"Fragmentase_{m.group('val')}"
    m = _DNASE_RE.search(text)
    if m:
        lvl = m.group("lvl").lower()
        return "none" if lvl == "a" else f"DNase_{lvl}"
    return "none"


def _extract_inhibitor(text: str) -> str:
    m = _INHIBITOR_RE.search(text)
    if m:
        return f"Humic_{m.group('vol')}"
    return "none"


def parse_filename(filename: str) -> dict:
    """Trích xuất metadata PROVEDIt từ tên mẫu / tên file (.hid/.fsa/.csv).

    Hỗ trợ cả mẫu đơn (single-source) và mẫu hỗn hợp (mixture):
      - A02_RD14-0003-15d2U60-0.25GF-Q4.5_01.5sec.hid
      - RD14-0003-31_32_35-1;2;1-M2c-I15-0.5GF-Q1.2_01.15sec.hid
    """
    name = Path(str(filename)).name
    for ext in (".hid", ".fsa", ".csv", ".txt"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break

    body = _WELL_PREFIX_RE.sub("", name.strip())
    body = _PROJECT_PREFIX_RE.sub("", body)

    # Locate template + kit
    m_tk = _TPL_KIT_RE.search(body)
    if not m_tk:
        raise ValueError(f"Không nhận diện được template/kit trong tên mẫu PROVEDIt: {filename}")
    template_ng = float(m_tk.group("tpl"))
    kit_key = m_tk.group("kit").upper()
    kit, default_cycles = KIT_ALIASES[kit_key]

    m_cyc = _CYCLES_RE.search(name)
    cycles = int(m_cyc.group("cyc")) if m_cyc else default_cycles

    # Tokens before template+kit encode donors, ratio, degradation, inhibitor
    prefix = body[: m_tk.start()].rstrip("-_")
    tokens = [t for t in prefix.split("-") if t]
    if not tokens:
        raise ValueError(f"Không tìm thấy thông tin người đóng góp trong tên mẫu: {filename}")

    donor_token = tokens[0]
    extra_tokens = tokens[1:]

    if "_" in donor_token:
        donors = [d.strip() for d in donor_token.split("_") if d.strip()]
        donor_suffix = ""
    else:
        m_single = re.match(r"^(?P<id>\d+)(?P<rest>.*)$", donor_token)
        if not m_single:
            raise ValueError(f"Không phân tích được donor ID từ '{donor_token}' trong {filename}")
        donors = [m_single.group("id")]
        donor_suffix = m_single.group("rest")

    noc = len(donors)
    genotype_set = "_".join(sorted(donors, key=_sort_donor_key))

    mix_ratio = None
    damage_parts = [donor_suffix] if donor_suffix else []
    for tok in extra_tokens:
        if ";" in tok or ":" in tok:
            mix_ratio = tok.replace(":", ";")
        else:
            damage_parts.append(tok)

    if mix_ratio is None:
        mix_ratio = "1" if noc == 1 else ";".join(["1"] * noc)

    damage_str = "-".join(damage_parts)
    degradation = _extract_degradation(damage_str)
    inhibitor = _extract_inhibitor(damage_str)

    return {
        "noc": int(noc),
        "kit": kit,
        "cycles": int(cycles),
        "template_ng": template_ng,
        "degradation": degradation,
        "inhibitor": inhibitor,
        "mix_ratio": mix_ratio,
        "genotype_set": genotype_set,
    }
