import os
import json
import base64
from io import BytesIO
from typing import Any, Dict

import streamlit as st
from groq import Groq
from PIL import Image, ImageOps

# ------------------------------------------------------------
# CropSaathi AI | Crop leaf screening and farmer support
# ------------------------------------------------------------
APP_TITLE = "CropSaathi AI"
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
DEFAULT_CHAT_MODEL = "openai/gpt-oss-120b"
# Groq on_demand tier limits output to 1000 tokens/min for some models, so keep replies short.
DEFAULT_VISION_MAX_TOKENS = 700
DEFAULT_CHAT_MAX_TOKENS = 700

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- Styling -----------------------
st.markdown(
    """
    <style>
    :root {
        --ink: #F2F8F4;
        --green: #4CC585;
        --green-dark: #0D4B31;
        --green-soft: #1B4630;
        --mint: #12301F;
        --gold: #E8B84A;
        --line: #2F5A43;
    }

    .stApp {
        background:
            radial-gradient(circle at 5% 0%, rgba(40,120,80,.35), transparent 32%),
            linear-gradient(145deg, #0A1A12 0%, #0F2A1D 55%, #0B1D14 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }

    /* All normal text white on the dark background */
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMarkdownContainer"] *,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] *,
    .stApp [data-testid="stExpander"] summary *,
    .stApp [data-testid="stRadio"] * ,
    .stApp [data-testid="stCheckbox"] * {
        color: var(--ink);
    }

    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        letter-spacing: -0.025em;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F2A1D 0%, #0B2016 100%);
        border-right: 1px solid #2F5A43;
    }
    [data-testid="stSidebar"] * {
        color: #F2F8F4;
    }

    .hero {
        background: linear-gradient(120deg, #0D4B31 0%, #167447 58%, #258A58 100%);
        color: #FFFFFF !important;
        padding: 1.7rem 1.8rem;
        border-radius: 22px;
        border: 1px solid rgba(255,255,255,.24);
        box-shadow: 0 12px 0 #072A1B, 0 18px 28px rgba(0,0,0,.35);
        margin: .25rem 0 1.35rem 0;
    }
    .hero h1, .hero h2, .hero p, .hero span {
        color: #FFFFFF !important;
    }
    .hero h1 {
        margin: 0 0 .35rem 0;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        font-weight: 850;
    }
    .hero p { margin: 0; opacity: .96; font-size: 1.02rem; }

    .section-card {
        background: rgba(255,255,255,.07);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 5px 0 #0A2016, 0 10px 22px rgba(0,0,0,.3);
        margin: .4rem 0 1rem 0;
    }
    .section-card, .section-card p, .section-card li, .section-card span,
    .section-card div, .section-card h1, .section-card h2,
    .section-card h3, .section-card h4 {
        color: #FFFFFF;
    }
    .mini-label {
        color: #BFE3CB !important;
        font-size: .82rem;
        font-weight: 750;
        text-transform: uppercase;
        letter-spacing: .08em;
    }
    .pill {
        display: inline-block;
        padding: .28rem .7rem;
        border-radius: 999px;
        background: #1E4A32;
        color: #E4F7EA !important;
        border: 1px solid #3F7A58;
        font-weight: 700;
        font-size: .82rem;
    }

    /* High-contrast form controls */
    .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
        background: #12301F !important;
        color: #FFFFFF !important;
        border: 1px solid #4A8A64 !important;
        border-radius: 11px !important;
    }
    .stSelectbox div[data-baseweb="select"] * { color: #FFFFFF !important; }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: #A9C8B3 !important;
        opacity: 1 !important;
    }
    [data-baseweb="popover"] li, [data-baseweb="popover"] li * {
        color: #FFFFFF !important;
        background: #12301F;
    }
    [data-testid="stFileUploader"] {
        background: #12301F;
        border: 1.5px dashed #4A8A64;
        border-radius: 16px;
        padding: .55rem;
    }
    [data-testid="stFileUploader"] * { color: #F2F8F4 !important; }
    [data-testid="stFileUploader"] button { background: #1E4A32 !important; border: 1px solid #4A8A64 !important; }

    /* Raised 3D buttons */
    div.stButton > button, div.stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(180deg, #258A58 0%, #176B45 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #0E5637 !important;
        border-radius: 13px !important;
        font-weight: 800 !important;
        min-height: 2.85rem;
        padding: .55rem 1.15rem !important;
        box-shadow: 0 5px 0 #0A432B, 0 8px 14px rgba(0,0,0,.3) !important;
        transition: transform .12s ease, box-shadow .12s ease, filter .12s ease;
    }
    div.stButton > button *, div.stDownloadButton > button *,
    [data-testid="stFormSubmitButton"] > button * { color: #FFFFFF !important; }
    div.stButton > button:hover, div.stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {
        filter: brightness(1.1);
        transform: translateY(-2px);
        box-shadow: 0 7px 0 #0A432B, 0 11px 18px rgba(0,0,0,.35) !important;
    }
    div.stButton > button:active, div.stDownloadButton > button:active,
    [data-testid="stFormSubmitButton"] > button:active {
        transform: translateY(3px);
        box-shadow: 0 2px 0 #0A432B !important;
    }

    button[data-baseweb="tab"], button[data-baseweb="tab"] * {
        color: #D8F3DF !important;
        font-weight: 750 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] * {
        color: #FFFFFF !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom-color: #4CC585 !important;
    }

    [data-testid="stMetric"] {
        background: #12301F;
        border: 1px solid #2F5A43;
        border-radius: 15px;
        padding: .8rem 1rem;
        box-shadow: 0 4px 0 #0A2016;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #BFE3CB !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #FFFFFF !important; }

    [data-testid="stChatMessage"] {
        background: #12301F;
        border: 1px solid #2F5A43;
        border-radius: 15px;
    }
    [data-testid="stChatMessage"] * { color: #FFFFFF !important; }
    .stAlert { border-radius: 13px; }
    .stAlert, .stAlert * { color: #FFFFFF !important; }

    .footer-note {
        color: #BFE3CB !important;
        font-size: .84rem;
        text-align: center;
        padding: 1.2rem 0 .3rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- Helpers -----------------------
def get_setting(name: str, default: str = "") -> str:
    """Read Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name, None)
    except Exception:
        value = None
    return str(value or os.getenv(name, default) or default).strip()


def get_api_key() -> str:
    return get_setting("GROQ_API_KEY")


def get_client() -> Groq:
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml "
            "or Streamlit Cloud → App settings → Secrets."
        )
    return Groq(api_key=key)


def image_to_data_url(uploaded_file, max_side: int = 1600) -> str:
    """Validate, orient, resize and JPEG-encode an uploaded image."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def safe_json_loads(raw: str) -> Dict[str, Any]:
    """Parse model JSON, including JSON wrapped in Markdown fences."""
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {"summary": raw}
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(cleaned[start:end + 1])
                return value if isinstance(value, dict) else {"summary": raw}
            except Exception:
                pass
    return {"summary": raw}


def as_text(value: Any, fallback: str = "Not clearly determined from the image.") -> str:
    if value is None or value == "":
        return fallback
    if isinstance(value, list):
        return "\n".join(f"• {item}" for item in value)
    if isinstance(value, dict):
        return "\n".join(f"**{k}:** {v}" for k, v in value.items())
    return str(value)


def _max_tokens(name: str, default: int) -> int:
    try:
        return max(200, int(get_setting(name, str(default))))
    except (TypeError, ValueError):
        return default


def run_crop_analysis(image_data_url: str, language: str, crop_hint: str, location: str) -> Dict[str, Any]:
    client = get_client()
    vision_model = get_setting("GROQ_VISION_MODEL", DEFAULT_VISION_MODEL)

    language_instruction = {
        "English": "Write the complete response in clear, simple English.",
        "اردو": "جواب آسان اور واضح اردو میں دیں۔",
        "Roman Urdu": "Jawab asaan aur wazeh Roman Urdu mein dein.",
    }.get(language, "Write in simple English.")

    prompt = f"""
You are CropSaathi AI, a cautious crop-health screening assistant for farmers,
especially smallholder farmers in Pakistan.

{language_instruction}
Possible crop supplied by user: {crop_hint or "Not specified"}.
Location supplied by user: {location or "Not specified"}.

Inspect the uploaded plant/leaf image. Do not claim certainty when the image is
unclear. This is a preliminary visual screening, not a laboratory diagnosis.
Consider disease, pest, nutrient deficiency, water stress, heat, spray injury,
and normal ageing as possible explanations.

Return ONLY a valid JSON object with these keys:
{{
 "crop": "likely crop or Unknown",
 "issue": "most likely issue or No clear issue",
 "observations": ["visible evidence only"],
 "possible_causes": ["ranked possibilities, with uncertainty"],
 "confidence_level": "Low, Medium, or High (qualitative only)",
 "immediate_steps": ["safe practical steps"],
 "management_options": ["integrated crop management options; no unsupported chemical dose"],
 "prevention": ["preventive practices"],
 "safety": ["handling and food safety precautions"],
 "when_to_seek_help": "when and where to consult an agriculture officer",
 "image_quality": "brief comment on image clarity",
 "limitations": "what cannot be confirmed from this image"
}}

Keep the answer SHORT: at most 3 items per list, each item under 20 words,
and every text field under 30 words.

Important safeguards:
- Never invent a pesticide brand, exact pesticide dose, or spray schedule.
- Do not recommend mixing chemicals.
- Prefer non-chemical and integrated pest management steps first.
- If recommending any pesticide category, tell the user to follow the locally
  registered product label and consult a qualified local agriculture officer.
- Do not state a numeric probability or calibrated confidence percentage.
- If the image does not show enough detail, clearly say so and request a closer,
  well-lit photo of both leaf surfaces and the whole plant.
"""

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        temperature=0.2,
        max_completion_tokens=_max_tokens("GROQ_VISION_MAX_TOKENS", DEFAULT_VISION_MAX_TOKENS),
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    result = safe_json_loads(raw)
    result["_model"] = vision_model
    return result


def run_farmer_chat(question: str, language: str, assessment: Dict[str, Any] | None) -> str:
    client = get_client()
    chat_model = get_setting("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL)

    language_instruction = {
        "English": "Answer in simple, practical English.",
        "اردو": "آسان اور عملی اردو میں جواب دیں۔",
        "Roman Urdu": "Asaan aur amli Roman Urdu mein jawab dein.",
    }.get(language, "Answer in simple English.")

    context = ""
    if assessment:
        compact = {k: v for k, v in assessment.items() if not k.startswith("_")}
        context = "\nCurrent crop image assessment (preliminary):\n" + json.dumps(
            compact, ensure_ascii=False
        )[:7000]

    system_prompt = f"""
You are CropSaathi AI, a friendly agricultural information assistant for farmers.
{language_instruction}
Give practical, clearly structured and cautious guidance suitable for Pakistan.
Ask for crop, location, crop stage, symptoms and duration if essential details are missing.
Do not pretend to be a local agriculture officer or laboratory.
Do not invent pesticide brands, application rates, or registration status.
Never advise mixing pesticides. For chemical use, direct the farmer to the
locally registered product label and a qualified agriculture extension officer.
Distinguish likely causes from confirmed diagnosis.
Keep answers brief (under 150 words) unless the farmer asks for more detail.
{context}
"""
    history = st.session_state.get("chat_history", [])[-8:]
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model=chat_model,
        messages=messages,
        max_completion_tokens=_max_tokens("GROQ_CHAT_MAX_TOKENS", DEFAULT_CHAT_MAX_TOKENS),
    )
    return response.choices[0].message.content or "Sorry, I could not generate a response."


def render_assessment(data: Dict[str, Any]) -> None:
    st.markdown("### 🌿 Crop health screening")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="mini-label">Likely crop</div>', unsafe_allow_html=True)
        st.markdown(f"**{as_text(data.get('crop'))}**")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="mini-label">Possible issue</div>', unsafe_allow_html=True)
        st.markdown(f"**{as_text(data.get('issue'))}**")
        st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "Preliminary visual screening only. A photo cannot confirm a diagnosis "
        "or replace local field inspection."
    )

    sections = [
        ("What is visible", "observations"),
        ("Possible causes", "possible_causes"),
        ("Safe immediate steps", "immediate_steps"),
        ("Management options", "management_options"),
        ("Prevention", "prevention"),
        ("Safety precautions", "safety"),
    ]
    for heading, key in sections:
        value = data.get(key)
        if value:
            with st.expander(heading, expanded=(key in ("observations", "immediate_steps"))):
                st.markdown(as_text(value))

    st.markdown("**Qualitative confidence:** " + as_text(data.get("confidence_level"), "Low"))
    st.markdown("**When to seek local help:** " + as_text(data.get("when_to_seek_help")))
    st.markdown("**Image quality:** " + as_text(data.get("image_quality")))
    st.caption("Limitations: " + as_text(data.get("limitations")))
    st.caption("Model used: " + str(data.get("_model", DEFAULT_VISION_MODEL)))


# ---------------------------- Header ------------------------
st.markdown(
    """
    <div class="hero">
      <div class="mini-label" style="color:#D8F3DF !important;">SMART FARMING • SIMPLE GUIDANCE</div>
      <h1>🌱 CropSaathi AI</h1>
      <p>Your crop-health companion — upload a leaf photo, understand possible issues,
      and explore safer next steps.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------- Sidebar -----------------------
with st.sidebar:
    st.markdown("## 🌾 CropSaathi")
    st.markdown('<span class="pill">Farmer support assistant</span>', unsafe_allow_html=True)
    language = st.selectbox("Response language", ["English", "اردو", "Roman Urdu"])
    st.divider()
    st.markdown("**AI model settings**")
    st.caption(f"Vision: {get_setting('GROQ_VISION_MODEL', DEFAULT_VISION_MODEL)}")
    st.caption(f"Chat: {get_setting('GROQ_CHAT_MODEL', DEFAULT_CHAT_MODEL)}")
    st.divider()
    st.markdown("**Quick tips**")
    st.write("• Photograph leaves in daylight.")
    st.write("• Include both healthy and affected leaves.")
    st.write("• Avoid blurry or distant photos.")
    st.write("• Share your district and crop stage for better guidance.")
    st.divider()
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

if "assessment" not in st.session_state:
    st.session_state.assessment = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------- Main tabs ---------------------
tab_scan, tab_chat, tab_guide = st.tabs(
    ["📷 Scan a crop", "💬 Ask CropSaathi", "📘 How to use"]
)

with tab_scan:
    st.markdown("## Check a crop leaf")
    st.write("Upload a clear photo. CropSaathi will identify visible symptoms and suggest cautious next steps.")
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        uploaded = st.file_uploader(
            "Upload crop or leaf photograph",
            type=["jpg", "jpeg", "png"],
            help="JPG or PNG. Keep the image below 8 MB for a smoother upload.",
        )
        crop_hint = st.text_input("Crop name (optional)", placeholder="e.g. cotton, wheat, tomato, mango")
        location = st.text_input("Your location (optional)", placeholder="e.g. Hyderabad, Sindh")
        if uploaded is not None:
            if uploaded.size > 8 * 1024 * 1024:
                st.error("This image is larger than 8 MB. Please resize it and upload again.")
                uploaded = None
            else:
                try:
                    preview = Image.open(uploaded)
                    st.image(preview, caption="Uploaded crop photograph", use_container_width=True)
                except Exception:
                    st.error("The uploaded file is not a valid image. Please try another JPG or PNG.")

        analyse = st.button("🔍 Analyse crop image", type="primary", use_container_width=True, disabled=(uploaded is None))

    with right:
        st.markdown(
            """
            <div class="section-card">
              <div class="mini-label">What you will receive</div>
              <h3>🌿 Practical crop guidance</h3>
              <p>• Likely crop and visible symptoms</p>
              <p>• Possible causes to consider</p>
              <p>• Immediate, safer management steps</p>
              <p>• Prevention and when to seek expert help</p>
              <hr style="border-color:#2F5A43;">
              <p><b>Important:</b> AI screening is not a confirmed diagnosis.
              A local agriculture officer can inspect the crop and advise on
              locally registered treatments.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyse and uploaded is not None:
        try:
            with st.spinner("CropSaathi is examining the image..."):
                uploaded.seek(0)
                image_data_url = image_to_data_url(uploaded)
                result = run_crop_analysis(image_data_url, language, crop_hint, location)
                st.session_state.assessment = result
            st.success("Image screening completed.")
        except Exception as exc:
            st.error("Crop analysis could not be completed.")
            st.code(str(exc))
            st.caption(
                "Check that your Groq API key is valid, both model IDs are available "
                "to your account, and your internet connection is working."
            )

    if st.session_state.assessment:
        render_assessment(st.session_state.assessment)

with tab_chat:
    st.markdown("## Ask an agriculture question")
    st.write("Ask about crop care, symptoms, irrigation, soil health, pests, or safe farm practices.")
    if st.session_state.assessment:
        st.success("Your latest crop image screening is available as context for this chat.")

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input("Type your question here...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Preparing practical guidance..."):
                try:
                    answer = run_farmer_chat(question, language, st.session_state.assessment)
                    st.markdown(answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                except Exception as exc:
                    error_message = f"Sorry, I could not answer just now. Technical detail: {exc}"
                    st.error(error_message)
                    # Keep the user's question in history; do not store a fake assistant answer.

with tab_guide:
    st.markdown("## How to get a useful result")
    st.markdown(
        """
        1. Select your preferred response language from the sidebar.
        2. Open **Scan a crop** and upload a clear JPG or PNG photo.
        3. Enter the crop name and district if known.
        4. Select **Analyse crop image** and review the preliminary screening.
        5. Open **Ask CropSaathi** to ask follow-up questions.

        ### Photographing tips
        - Take the picture in natural daylight.
        - Focus closely on the affected leaf.
        - Include the underside of the leaf if pests are suspected.
        - If possible, upload separate photos of the whole plant and affected area.

        ### Responsible use
        CropSaathi AI provides preliminary information, not a laboratory diagnosis.
        Do not apply pesticides based only on an AI response. Follow the locally
        registered product label and consult a qualified agriculture extension
        officer before chemical treatment.
        """
    )

st.markdown(
    '<div class="footer-note">CropSaathi AI • Built to support informed, safer farming decisions • '
    'AI-generated guidance should be verified locally.</div>',
    unsafe_allow_html=True,
)
