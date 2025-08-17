
import os, re, json
from typing import Dict, Any
from openai import OpenAI

# DEBUG enabled by default in v32
DEBUG = True
def _dbg(msg):
    if DEBUG:
        print(f"[PRAB v32.1 DEBUG] {msg}")

def _read_rules() -> str:
    try:
        with open("prab/config/rules_aug2025.md", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""

RULES_TEXT = _read_rules()

SYSTEM_PROMPT = f"""
You are PR.A.B — a registrar-grade neurosurgical triage assistant for CUH.
Follow the August 2025 locked rules EXACTLY. Use the structure:

- Age + Sex first line (e.g., 68M).
- Presenting complaint + duration
- PMH
- MH (neurosurgically relevant only)
- SH (functional baseline)
- O/e
- Imaging summary (≤2 lines: key finding + key negatives)

(Insert one blank line here.)

Then EITHER:
- **Missing Information Required** (ONLY if triggered by operative/infection/CES), OR
- **Triage Status – <icon>** and **Plan** (when information is complete).

Keep concise; neutral wording; no protocol names or operative directives.
Rules (for reference): {RULES_TEXT}
"""

INFECTION_POS = [
    r"fever|pyrexia|febrile",
    r"purulent|pus|discharge",
    r"abscess|empyema|collection",
    r"wound\s+infection|dehiscence|sinus\s+to\s+skin",
    r"discitis|osteomyelitis",
    r"meropenem|vancomycin|linezolid|piperacillin|tazobactam",
    r"raised\s*crp|\bcrp\s*\d{2,}",
]
CES_POS = [
    r"urinary\s+retention",
    r"pvr\b|post-void|postvoid",
    r"saddle\s+(anaesthesia|anesthesia|numbness)",
    r"(reduced|flaccid)\s+anal\s+tone",
    r"faecal\s+incontinence|fecal\s+incontinence",
    r"bilateral\s+sciatica|progressive\s+bilateral\s+leg\s+neurology",
]
SEVERE_CUES = [
    r"midline\s+shift",
    r"mass\s+effect(?!\s*not)",
    r"herniation|uncal|tonsillar",
    r"hydrocephalus|dilated\s+ventricles",
    r"decline\s+in\s+gcs|drop\s+in\s+gcs",
    r"compressed\s+basal\s+cisterns|effaced|sulcal\s+effacement",
]
OPERATIVE_TERMS = [
    r"evacuation|decompression|craniectomy|craniotomy|burr\s+hole|drainage|clip|coil|theatre|surgery|washout|source\s+control"
]

def _client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)

def _text(t: str) -> str:
    return (t or "").lower()

def _normalize_newlines(s: str) -> str:
    return s.replace("\\\\n", "\n").replace("\\n", "\n")

def _strip_model_missing_if_not_allowed(s: str, allowed: bool) -> str:
    if allowed:
        return s
    lines = s.splitlines()
    out = []
    skipping = False
    for ln in lines:
        if not skipping and ln.strip().lower().startswith("missing information required"):
            skipping = True
            continue
        if skipping:
            if ln.strip() == "" or ln.strip().lower().startswith(("triage status", "plan", "age", "presenting", "pmh", "mh", "sh", "o/e", "imaging summary")):
                skipping = False
                if ln.strip() != "":
                    out.append(ln)
            continue
        out.append(ln)
    return "\n".join(out).strip()

def _parse_age_sex(t: str):
    tl = _text(t)
    m = re.search(r'(?<!\d)(\d{1,3})\s*([mf])\b', tl)
    if m: return m.group(1), m.group(2).upper()
    m = re.search(r'\b(age[:\s]+)?(\d{1,3})\b', tl)
    age = m.group(2) if m else None
    sex = 'M' if re.search(r'\bmale\b', tl) else ('F' if re.search(r'\bfemale\b', tl) else None)
    return age, sex

def _first_line_age_sex(ref_text: str) -> str:
    age, sex = _parse_age_sex(ref_text)
    if age and sex: return f"{age}{sex}"
    if age: return f"Age {age}"
    return "Age Not provided"

def _has_full_radiology_report(t: str) -> bool:
    tl = _text(t)
    if "imaging report" in tl or "report:" in tl: return True
    terms = ["midline shift","mass effect","ventricle","cistern","extra-axial","intra-axial","sulcal","oedema","edema","contrast","enhancement","fracture","restricted diffusion","dwi","adc","herniation"]
    return sum(k in tl for k in terms) >= 3 and len(tl) > 250

def _focal_neuro_documented(t: str) -> bool:
    tl = _text(t)
    if any(k in tl for k in ["no focal deficit","no focal neurology","nad","pns - nad","cerebellar exam - nad","no focal neurological deficit"]): return True
    if any(k in tl for k in ["hemiparesis","hemiplegia","aphasia","dysphasia","cranial nerve palsy","new weakness","new numbness","pronator drift"]): return True
    return False

def _pos_regex_any(patterns, text):
    tl = _text(text)
    for pat in patterns:
        neg_guard = r"(no|not|denies|without|afebrile)\W{0,12}$"
        for m in re.finditer(pat, tl):
            start = max(0, m.start()-20)
            window = tl[start:m.start()]
            if not re.search(neg_guard, window):
                return True
    return False

def _infection_suspected(t: str) -> bool:
    return _pos_regex_any(INFECTION_POS, t)

def _ces_suspected(t: str) -> bool:
    return _pos_regex_any(CES_POS, t)

def _is_small_benign_sdh(t: str) -> bool:
    tl = _text(t)
    mentions_sdh = ("sdh" in tl) or ("subdural" in tl)
    size_ok = re.search(r"(?:up to\s*)?(?:≤|<=)?\s*(5|6)\s*mm", tl) is not None
    benign = ("no midline shift" in tl) or ("no mass effect" in tl) or ("no significant mass effect" in tl)
    gcs_ok = ("gcs 15" in tl) or ("gcs 15/15" in tl) or ("gcs e4 v5 m6" in tl)
    return mentions_sdh and size_ok and benign and gcs_ok

def _operative_considered(t: str) -> bool:
    if _is_small_benign_sdh(t): return False
    if _pos_regex_any(SEVERE_CUES, t): return True
    if _pos_regex_any(OPERATIVE_TERMS, t): return True
    return False

def build_missing_list(ref_text: str) -> list[str]:
    if _is_small_benign_sdh(ref_text):
        _dbg("Benign SDH guard active: suppress missing info.")
        return []
    missing = []
    need_neuro = not _focal_neuro_documented(ref_text)
    need_full = not _has_full_radiology_report(ref_text)
    inf = _infection_suspected(ref_text)
    ces = _ces_suspected(ref_text)
    op = _operative_considered(ref_text)
    _dbg({"infection_suspected": inf, "ces_suspected": ces, "operative_considered": op})

    triggered = False
    if inf:
        triggered = True
        missing += [
            "CRP, WCC, temperature.",
            "Recent infections and blood cultures (if relevant).",
            "Wound status (if post-op): dehiscence, discharge, sinus to skin.",
            "Immunosuppression status and antibiotics already given (drug, dose, time).",
        ]
    if ces:
        triggered = True
        missing += [
            "Post-void residual bladder scan.",
            "Saddle anaesthesia, anal tone, and S2–S4 sensation.",
        ]
    if op:
        triggered = True
        missing += [
            "FBC (Hb, WCC, platelets).",
            "Coagulation (PT, APTT, INR).",
            "U&E (Na, K+, Creatinine/eGFR).",
            "Group & Save / Crossmatch.",
            "Last dose/time of any anticoagulant/antiplatelet.",
        ]

    if triggered:
        if need_full: missing.insert(0, "Complete radiology report (not just a summary).")
        if need_neuro: missing.insert(0, "Presence/absence of focal neurological deficits.")

    seen, out = set(), []
    for x in missing:
        if x not in seen:
            out.append(x); seen.add(x)
    _dbg({"triggered": triggered, "missing": out})
    return out

def _neutralise(text: str) -> str:
    reps = [
        (r"(?im)^\\s*Admit under.*$", "Requires urgent transfer to CUH for assessment +/- management"),
        (r"(?im)^\\s*Proceed to .*operat.*$", "Neurosurgical assessment +/- intervention as indicated"),
        (r"(?im)as per .*protocol", ""),
        (r"(?im)per CUH .*protocol", ""),
        (r"(?im)\\(.*protocol.*\\)", ""),
        (r"(?im)Initiate empiric .*antibiotics.*$", "Initiate empirical CNS-cover IV antibiotics after cultures"),
        (r"(?im)Start empiric .*antibiotics.*$", "Initiate empirical CNS-cover IV antibiotics after cultures"),
    ]
    out = text
    for pat, rep in reps:
        out = re.sub(pat, rep, out)
    return out.replace("\\\\n", "\\n")

def _format_sections(text: str, ref_text: str) -> str:
    text = text.replace("\\r\\n", "\\n").replace("\\n\\n\\n", "\\n\\n")
    text = re.sub(r"(?i)imaging summary\\s*\\(.*?\\)", "Imaging summary", text)
    first = _first_line_age_sex(ref_text)
    raw = text.split("\\n")
    while raw and raw[0].strip() == "":
        raw.pop(0)
    if raw:
        if re.match(r'(?i)^age', raw[0]) or not re.match(r'^\\d{1,3}[MF]$', raw[0]):
            raw[0] = first
    else:
        raw = [first]
    text = "\\n".join(raw)
    text = re.sub(r"(?m)^(Imaging summary.*)$", r"\\1\\n", text)
    return re.sub(r"\\n{3,}", "\\n\\n", text)

def _final_sanitize(text: str, trigger: bool) -> str:
    if trigger:
        return text
    return re.sub(r"(?is)\n*\s*Missing Information Required:.*$", "", text).strip()

def initial_phase_llm(api_key: str, referral_text: str) -> Dict[str, Any]:
    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Referral text:\\n{referral_text}\\n\\n"
                "Task: Produce the SUMMARY only.\\n"
                "- Do NOT include any 'Missing Information', 'Plan', or 'Triage' sections.\\n"
                "- Keep 'Imaging summary' ≤2 lines (key finding + key negatives). Keep concise."
            }
        ],
    )
    summary = _neutralise(resp.output_text)
    gaps = build_missing_list(referral_text)
    triggered = len(gaps) > 0
    _dbg({"phase":"initial","triggered":triggered})

    summary = _strip_model_missing_if_not_allowed(summary, allowed=triggered)
    summary = re.sub(r"(?is)\\*\\*?\\s*plan.*", "", summary)
    summary = re.sub(r"(?is)triage.*", "", summary)
    summary = _format_sections(summary, referral_text)
    summary = _normalize_newlines(summary)

    if triggered:
        miss = "**Missing Information Required:**\\n" + "\\n".join(f"- {x}" for x in gaps)
        text_out = summary.strip() + "\\n\\n" + miss + "\\n"
    else:
        text_out = summary.strip() + "\\n\\n_Core information present. Ready to generate triage and plan._\\n"

    text_out = _final_sanitize(text_out, trigger=triggered)
    return {"text": text_out, "missing_triggered": triggered}

def final_phase_llm(api_key: str, referral_text: str, referrer_update: str) -> str:
    combined = (referral_text or "") + "\\n" + (referrer_update or "")
    gaps = build_missing_list(combined)
    triggered = len(gaps) > 0
    _dbg({"phase":"final-precheck","triggered":triggered})
    if triggered:
        init = initial_phase_llm(api_key, combined)
        return init["text"]

    client = _client(api_key)
    resp = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Referral text (complete):\\n{combined}\\n\\n"
                "Task: Produce SUMMARY + 'Triage Status – <icon>' + concise PLAN (neutral template phrasing).\\n"
                "- Keep imaging ≤2 lines and insert a blank line before the triage line."
            }
        ],
    )
    out = _neutralise(resp.output_text)
    out = _strip_model_missing_if_not_allowed(out, allowed=False)
    out = _format_sections(out, combined)
    out = _normalize_newlines(out)

    # Normalize triage placement
    lines = out.splitlines()
    triage_icon = None
    new_lines = []
    for ln in lines:
        lnl = ln.lower()
        if "triage" in lnl and any(ic in ln for ic in ["🔴","🟠","🟢"]):
            triage_icon = "🔴" if "🔴" in ln else "🟠" if "🟠" in ln else "🟢"
            continue
        new_lines.append(ln)
    if triage_icon:
        new_lines.append("")
        new_lines.append(f"Triage Status – {triage_icon}")
    out = "\\n".join(new_lines)
    out = _normalize_newlines(out)

    out = _final_sanitize(out, trigger=False)
    return out
