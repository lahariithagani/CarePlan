import streamlit as st
import fitz
import json
import re
import html
import hashlib
import os
import time
from google import genai
from google.genai import types

st.set_page_config(page_title="CarePlan | HC-02", page_icon="💚", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif}
.stApp {background:#f6f9f6;color:#203b30}
section[data-testid="stSidebar"] {background:#edf4ee}
.hero {background:linear-gradient(120deg,#e2f1e6,#f8fcf8);padding:28px;border-radius:20px;border:1px solid #d7e8da;margin-bottom:20px}
.hero h1 {font-family:Manrope;color:#174b39;margin:8px 0;font-size:2.25rem}
.hero p {color:#486454;margin:0;font-size:1.05rem}
.eyebrow {display:inline-block;background:#e7f3e9;color:#246044;padding:5px 11px;border-radius:20px;font-size:12px;font-weight:700}
.helper {color:#61756a;font-size:.92rem}
.safe {background:#fff7e6;border:1px solid #f0d79c;border-radius:12px;padding:13px;color:#654c16}
.section-card {background:white;border:1px solid #dce8df;border-radius:15px;padding:16px;margin:8px 0}
.urgent {background:#fff2f0;border:1px solid #f1c6bf;border-radius:14px;padding:15px}
div[data-testid="stMetric"] {background:white;border:1px solid #dce8df;padding:12px;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <span class="eyebrow">HC-02 • Made for patients and family caregivers</span>
  <h1>CarePlan</h1>
  <p>Understand the hospital's instructions. Know what to do at home.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 💚 CarePlan")
    page = st.radio("Menu", ["Make a home care plan", "About & safety"])
    language = st.selectbox("Show care plan in", ["English", "Telugu"])
    st.caption("For patients and the family members helping with their care.")

if "result" not in st.session_state:
    st.session_state.result = None
if "digest" not in st.session_state:
    st.session_state.digest = ""

MODEL = "gemini-3.5-flash-lite"

def api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

def ask_json(prompt, content, retries=2):
    key = api_key()
    if not key:
        raise RuntimeError("Gemini API key missing. Add GEMINI_API_KEY to .streamlit/secrets.toml.")
    client = genai.Client(api_key=key)
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[prompt, content],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            if not response.text:
                raise RuntimeError("The AI returned an empty response. Please try again.")
            return json.loads(response.text)
        except Exception as exc:
            last_error = exc
            message = str(exc).upper()
            if attempt < retries and ("503" in message or "UNAVAILABLE" in message or "429" in message):
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(str(last_error))

def extract(source_text):
    prompt = """Read this discharge summary and extract ONLY what is explicitly written.
Return valid JSON with exactly this structure:
{
 "patient_name": null,
 "diagnosis": null,
 "discharge_date": null,
 "medicines":[{"name":"","strength":null,"dose":null,"frequency":null,"timing":null,"food_instruction":null,"duration":null,"special_instruction":null,"source_quote":""}],
 "warning_signs":[{"instruction":"","source_quote":""}],
 "diet":[{"instruction":"","source_quote":""}],
 "activity":[{"instruction":"","source_quote":""}],
 "follow_up":[{"instruction":"","date":null,"source_quote":""}],
 "other_instructions":[{"instruction":"","source_quote":""}],
 "unclear_items":[]
}
Do not infer missing details. Preserve medicine names, every dose, strength, frequency, duration, date, and number exactly.
Every extracted instruction must include its exact supporting source_quote. If something is unclear, put it in unclear_items. Use empty lists when a category is absent."""
    return ask_json(prompt, source_text)

def simplify(data):
    prompt = """Rewrite the extracted discharge instructions in clear, kind, everyday English that a patient or family caregiver can understand (about Class 8 reading level).
Return JSON with these keys only: diagnosis_explanation, medicines, warning_signs, diet, activity, follow_up, other_instructions.
Keep the exact same number of items and same order in every list. Do not add, remove, guess, or change any medical instruction.
Preserve every medicine name, strength, dose, frequency, date, duration, and unit exactly.
For medicines, retain all fields and values. Use short sentences. If a source instruction is unclear, keep it marked as unclear rather than guessing."""
    return ask_json(prompt, json.dumps(data, ensure_ascii=False))

def translate(data):
    prompt = """Translate this patient-and-family home care plan into clear, natural, easy Telugu.
Return JSON with exactly the same keys, item counts, and item order as the input.
Do not add, remove, infer, or change any medical instruction.
Keep medicine names, brand/generic names, strengths, doses, numbers, units, frequencies, dates, and durations exactly as written in the source data. Translate explanatory wording and labels only.
Keep medicine details as structured fields. Use simple Telugu that a family caregiver can understand."""
    return ask_json(prompt, json.dumps(data, ensure_ascii=False))

def as_dict(item, text_key="instruction"):
    if isinstance(item, dict):
        return item
    return {text_key: str(item)}

def get_text(item, key="instruction"):
    if isinstance(item, dict):
        return str(item.get(key) or "")
    return str(item)

def number_tokens(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))

def walk_strings(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk_strings(v)
    elif isinstance(value, str):
        yield value

def validate(source, extracted, english_plan, telugu_plan=None):
    issues = []
    categories = ["medicines", "warning_signs", "diet", "activity", "follow_up", "other_instructions"]
    for key in categories:
        expected = len(extracted.get(key, []))
        actual_value = english_plan.get(key, [])
        actual = len(actual_value) if isinstance(actual_value, list) else -1
        if expected != actual:
            issues.append(f"{key.replace('_',' ')}: item count differs ({expected} extracted, {actual} in English plan).")
    for i, medicine in enumerate(extracted.get("medicines", [])):
        if i >= len(english_plan.get("medicines", [])):
            break
        med = as_dict(english_plan["medicines"][i], "name")
        for field in ["name", "strength", "dose", "frequency", "duration"]:
            original_value = medicine.get(field) if isinstance(medicine, dict) else None
            output_value = med.get(field)
            if original_value and str(original_value).lower() not in str(output_value or "").lower():
                issues.append(f"Medicine {i+1}: please compare {field} with the original.")
    if telugu_plan:
        en_numbers = number_tokens(" ".join(walk_strings(english_plan)))
        te_numbers = number_tokens(" ".join(walk_strings(telugu_plan)))
        missing = en_numbers - te_numbers
        if missing:
            issues.append("Some numbers may be missing in Telugu; compare all doses and dates with the original.")
    # Source-wide numbers are not used as a pass/fail test because they may include page,
    # phone, address or document reference numbers unrelated to care instructions.
    return issues

def fk_grade(text):
    words = re.findall(r"\b[\w'-]+\b", text)
    if len(words) < 3:
        return None
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", word.lower()))) for word in words)
    return round(0.39 * len(words) / sentences + 11.8 * syllables / len(words) - 15.59, 1)

def render_list(items, medicine=False):
    if not items:
        st.caption("Not stated in the discharge summary.")
        return
    for index, raw in enumerate(items, 1):
        item = as_dict(raw, "name" if medicine else "instruction")
        if medicine:
            name = item.get("name") or "Medicine name not clear"
            with st.container(border=True):
                st.markdown(f"**{index}. {name}**")
                fields = [
                    ("How much", "dose"),
                    ("Strength", "strength"),
                    ("When to give", "frequency"),
                    ("How to take", "timing"),
                    ("With food?", "food_instruction"),
                    ("For how long", "duration"),
                    ("Extra instruction", "special_instruction")
                ]
                for label, key in fields:
                    if item.get(key):
                        st.write(f"**{label}:** {item[key]}")
        else:
            st.markdown(f"• {get_text(item)}")

def list_html(items, medicine=False):
    if not items:
        return "<p>Not stated in the discharge summary.</p>"
    rows = []
    for raw in items:
        item = as_dict(raw, "name" if medicine else "instruction")
        if medicine:
            fields = [
                ("Medicine", item.get("name")), ("Strength", item.get("strength")),
                ("Dose", item.get("dose")), ("When", item.get("frequency")),
                ("How to take", item.get("timing")), ("Food", item.get("food_instruction")),
                ("Duration", item.get("duration")), ("Extra", item.get("special_instruction"))
            ]
            text = " | ".join(f"{label}: {value}" for label, value in fields if value)
        else:
            text = get_text(item)
        rows.append("<li>" + html.escape(str(text)) + "</li>")
    return "<ul>" + "".join(rows) + "</ul>"

def fridge(data, lang):
    if lang == "English":
        labels = ["Medicines to give", "When to get medical help", "Food and drink", "Daily activity", "Next hospital visit", "Other instructions"]
        title = "Home Care Plan for the Family"
    else:
        labels = ["మందులు", "వెంటనే వైద్య సహాయం ఎప్పుడు పొందాలి", "ఆహారం మరియు పానీయాలు", "రోజువారీ పనులు", "తదుపరి ఆసుపత్రి సందర్శన", "ఇతర సూచనలు"]
        title = "కుటుంబం కోసం ఇంటి సంరక్షణ ప్రణాళిక"
    keys = ["medicines", "warning_signs", "diet", "activity", "follow_up", "other_instructions"]
    blocks = ""
    for label, key in zip(labels, keys):
        blocks += f"<section><h2>{label}</h2>{list_html(data.get(key, []), key == 'medicines')}</section>"
    patient = html.escape(str(data.get("patient_name") or "Not specified"))
    diagnosis = html.escape(str(data.get("diagnosis") or "Not specified"))
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page{{size:A4;margin:12mm}}body{{font-family:Arial,sans-serif;color:#183d2d}}h1{{color:#17563d;font-size:24px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:9px}}section{{border:1px solid #d6e5d9;border-radius:10px;padding:9px;break-inside:avoid}}
h2{{font-size:14px;color:#176044;margin:0 0 5px}}li,p{{font-size:10.5px;line-height:1.35;margin:3px 0}}ul{{padding-left:17px}}
</style></head><body><h1>{title}</h1>
<p>Patient: {patient} | Diagnosis: {diagnosis}</p>
<div class="grid">{blocks}</div>
<p>Keep this sheet with the original discharge summary. If anything is unclear, contact the treating healthcare team. A healthcare professional must check this draft before it is followed.</p>
</body></html>"""

if page == "About & safety":
    st.subheader("About CarePlan")
    st.write("CarePlan turns a hospital discharge summary into a clearer home-care guide for the patient and the family members helping them.")
    st.markdown("**Designed for family caregivers:** clear medicine details, warning signs, food and activity guidance, and the next hospital visit.")
    st.markdown('<div class="safe"><b>Important safety note:</b> CarePlan is a prototype, not a medical professional. A qualified healthcare professional must compare every instruction with the original discharge summary before anyone follows it.</div>', unsafe_allow_html=True)
    st.write("Use fictional or synthetic summaries for demonstrations. Do not upload identifiable patient information without authorization and appropriate privacy safeguards.")
else:
    st.subheader("Create a home-care guide")
    st.write("Upload the discharge summary. CarePlan will organise the instructions into sections that are easier for patients and family caregivers to follow.")
    up = st.file_uploader("1. Choose the hospital discharge summary (PDF)", type=["pdf"])
    if up:
        try:
            document = fitz.open(stream=up.getvalue(), filetype="pdf")
            source = "\n".join(page.get_text() for page in document).strip()
            digest = hashlib.sha256(up.getvalue()).hexdigest()
            if digest != st.session_state.digest:
                st.session_state.digest = digest
                st.session_state.result = None
            if not source:
                st.error("We could not read selectable text from this PDF. It may be a scanned document; OCR is not included in this prototype.")
            else:
                st.success(f"PDF text found ({len(source):,} characters).")
                with st.expander("View text read from the hospital PDF"):
                    st.text(source)
                if st.button("2. Create my home-care guide", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Reading the hospital instructions..."):
                            extracted = extract(source)
                        with st.spinner("Rewriting the instructions in simple English..."):
                            english = simplify(extracted)
                        telugu = None
                        if language == "Telugu":
                            with st.spinner("Translating the care guide into Telugu..."):
                                telugu = translate(english)
                        issues = validate(source, extracted, english, telugu)
                        st.session_state.result = {
                            "source": source, "extracted": extracted,
                            "english": english, "telugu": telugu, "issues": issues
                        }
                    except Exception as exc:
                        st.error(f"Could not create the care guide: {exc}")
        except Exception as exc:
            st.error(f"Could not read this PDF: {exc}")

    result = st.session_state.result
    if result:
        extracted = result["extracted"]
        english = result["english"]
        telugu = result["telugu"]
        issues = result["issues"]
        shown = telugu if language == "Telugu" and telugu else english

        st.divider()
        st.subheader("Your family home-care guide")
        st.caption("Read this together with the original discharge summary.")
        if issues:
            st.warning("Review needed: automated checks found items that should be compared with the original. This plan is not verified.")
            for issue in issues:
                st.write("• " + issue)
        else:
            st.info("Basic automated checks found no flagged mismatch. This does not prove medical accuracy; professional review is still required.")

        col1, col2, col3 = st.columns(3)
        col1.metric("Patient", extracted.get("patient_name") or "Not stated")
        col2.metric("Diagnosis", extracted.get("diagnosis") or "Not stated")
        col3.metric("Medicines", len(extracted.get("medicines", [])))

        st.markdown("### 💊 Medicines to give")
        st.caption("Check the name, amount, timing and number of days against the original prescription.")
        render_list(shown.get("medicines", []), medicine=True)

        sections = [
            ("🚨 When to get medical help", "warning_signs"),
            ("🥗 Food and drink", "diet"),
            ("🚶 Daily activity and care at home", "activity"),
            ("📅 Next hospital visit", "follow_up"),
            ("ℹ️ Other instructions", "other_instructions")
        ]
        for title, key in sections:
            with st.container(border=True):
                st.markdown(f"### {title}")
                render_list(shown.get(key, []))

        st.markdown("### Reading level")
        grade = fk_grade(" ".join(walk_strings(english)))
        if grade is not None:
            st.metric("English readability estimate (Flesch–Kincaid)", grade)
            st.caption("This is an estimate, not a clinical or official evaluation score.")

        with st.expander("Show the extracted information and source quotes"):
            st.json(extracted)
        if telugu:
            with st.expander("Show Telugu care-plan data"):
                st.json(telugu)

        st.markdown("### 🧾 One-page family fridge sheet")
        sheet = fridge(shown, language)
        st.download_button(
            "Download family care sheet",
            sheet,
            "careplan_family_fridge_sheet.html",
            "text/html",
            use_container_width=True
        )
        st.caption("Open the downloaded file in a browser and choose Print → Save as PDF.")

        st.markdown('<div class="safe"><b>Please remember:</b> This is an AI-generated draft. A qualified healthcare professional must compare it with the original discharge summary before anyone follows it. If an instruction is unclear, contact the treating healthcare team.</div>', unsafe_allow_html=True)
