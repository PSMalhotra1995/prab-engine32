
import os
import streamlit as st
from dotenv import load_dotenv
import prab.engine.llm as llm_mod

st.set_page_config(page_title="Predictive Referrals Analysis for Brain & Spine — PRAB v32.1", layout="wide")

def sanitize_key(k: str) -> str:
    if not k: return ""
    for z in ["\u200b","\u200c","\u200d","\ufeff"]:
        k = k.replace(z, "")
    k = "".join(ch for ch in k if ord(ch) < 128)
    return k.strip()

# Sidebar DEBUG toggle
st.sidebar.header("Settings")
debug_toggle = st.sidebar.checkbox("Enable DEBUG logs", value=True)
llm_mod.DEBUG = debug_toggle

# Header
col_logo, col_text = st.columns([1, 4])
with col_logo:
    try:
        st.image("assets/prab_logo.png")
    except Exception:
        pass
with col_text:
    st.markdown(
        """
        <div style="margin-bottom: 0.5rem;">
          <div style="font-size: 2.2rem; font-weight: 800; line-height: 1.2; margin-bottom: 0.35rem; color:#000;">
            Predictive Referrals Analysis for Brain & Spine
          </div>
          <div style="font-size: 1.25rem; font-weight: 700; color:#000;">
            Department of Neurosurgery
          </div>
          <div style="font-size: 1.25rem; font-weight: 700; color:#000;">
            Cambridge University Hospitals NHS Foundation Trust
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
st.markdown("---")

# Env
load_dotenv()
if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = sanitize_key(os.getenv("OPENAI_API_KEY",""))

if not st.session_state.openai_api_key:
    st.warning("🔑 No OpenAI API key detected. Enter it below (session-only).")
    key_input = st.text_input("Enter your OpenAI API key", type="password", placeholder="sk-...")
    if key_input:
        st.session_state.openai_api_key = sanitize_key(key_input)
        st.success("✅ API key saved for this session. Reloading…")
        st.rerun()

if not st.session_state.openai_api_key:
    st.stop()

def _render_markdown(md: str):
    if not md:
        return
    md = md.replace("\r\n", "\n").replace("\\n", "\n")
    while "\n\n\n" in md:
        md = md.replace("\n\n\n", "\n\n")
    st.markdown(md)

# Initial referral
st.header("Referral")
ref_text = st.text_area("Paste the referral text", height=280)

if st.button("Generate Summary"):
    if not ref_text.strip():
        st.warning("Please paste the referral text first.")
    else:
        with st.spinner("Analysing referral…"):
            result = llm_mod.initial_phase_llm(st.session_state.openai_api_key, ref_text)
            st.session_state.initial_missing = result.get("missing_triggered", False)
            st.session_state.last_referral = ref_text
            st.subheader("Output")
            _render_markdown(result["text"])

# Only show update box when needed
if st.session_state.get("initial_missing"):
    st.header("Reply with the requested missing information")
    updates = st.text_area("Paste the requested items here", height=160)
else:
    updates = ""

if st.button("Generate Final Triage + Plan"):
    if not st.session_state.get("last_referral"):
        st.warning("Please run the initial summary first.")
    else:
        with st.spinner("Generating final registrar-style plan…"):
            out_md2 = llm_mod.final_phase_llm(st.session_state.openai_api_key, st.session_state.last_referral, updates)
            st.subheader("Final Output")
            _render_markdown(out_md2)

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#6b7280; font-size: 0.85rem;'>Powered by PRAB Engine v32.1</p>", unsafe_allow_html=True)
