"""
CropSaathi AI — AI-assisted crop image screening for Pakistani farmers.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Configure GROQ_API_KEY in .streamlit/secrets.toml or environment.
The app sends the uploaded image to Groq for analysis. Images and chat history
are held in Streamlit session state only; there is no database or permanent
image storage.
"""
from __future__ import annotations

import base64
import json
import os
from io import BytesIO
from typing import Any

import streamlit as st
from groq import Groq
from PIL import Image, UnidentifiedImageError

APP_TITLE = "CropSaathi AI"
# Use a currently available Groq vision-capable model. Override in Secrets
# if Groq changes model availability for your account.
DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"
DEFAULT_CHAT_MODEL = "llama-3.3-70b-versatile"
MAX_IMAGE_MB = 8

LANGUAGES = {
    "English": "English",
    "اردو": "Urdu",
    "Roman Urdu": "Roman Urdu",
}

SYSTEM_ANALYSIS = """You are CropSaathi AI, a cautious agricultural image-screening assistant
supporting farmers in Pakistan. You are not a plant pathologist and cannot confirm
a diagnosis from one photo. Analyse only visible evidence and clearly separate
observations from hypotheses.

Return valid JSON only, with this exact schema:
{
 "crop": "possible crop or Unknown",
 "crop_support": "high/medium/low/unknown",
 "assessment": "possible disease / pest / nutrient issue / environmental stress / unclear",
 "possible_disease": "name or Not identified",
 "confidence": null,
 "confidence_note": "Explain whether this is a qualitative judgement; never invent a numeric probability",
 "observations": ["visible features only"],
 "possible_causes": ["plausible causes, clearly qualified"],
 "other_explanations": ["alternatives such as pest, nutrient, water, sun or herbicide stress"],
 "explanation": "plain-language explanation",
 "crop_impact": "possible effect if the suspected issue is present",
 "immediate_steps": ["low-risk practical steps"],
 "management_options": ["general integrated pest/disease management options"],
 "prevention": ["prevention and monitoring guidance"],
 "chemical_safety": "Do not name products, active ingredients or dosages unless verified for this exact crop, diagnosis and Pakistan registration; otherwise say consult local agriculture extension / qualified agronomist.",
 "when_to_escalate": ["when and whom to contact"],
 "image_quality": "adequate/limited/poor",
 "limitations": ["what cannot be concluded from this image"]
}
Rules:
- confidence MUST be null. Do not manufacture a calibrated score.
- If crop or disease is not supported by visible evidence, say Unknown / Not identified.
- If image is blurry, distant, poorly lit, or not a plant, say so and avoid diagnosis.
- Never recommend a pesticide brand, chemical dose, tank mix, or off-label use.
- Prefer safe steps: isolate affected plants if practical, avoid overhead watering
  when leaf wetness is worsening disease, remove heavily affected material only
  when appropriate, clean tools, improve airflow, monitor spread. Do not state
  these are universally suitable; qualify them by crop and situation.
- Do not assume a disease is present just because a leaf has spots.
"""

SYSTEM_CHAT = """You are CropSaathi AI, a cautious agricultural helper for Pakistani farmers.
Use the current conversation and the supplied image assessment as context. Answer
in the language requested by the user (English, Urdu script, or Roman Urdu), using
simple farmer-friendly wording. Distinguish visible facts from possibilities.
Do not invent pesticide names, registration status, dosages, or guaranteed cures.
Do not diagnose with certainty from a photo. For chemical treatment, advise the
farmer to consult the local agriculture extension office or qualified agronomist
and follow the current Pakistan label/registration. If details are essential,
ask a short clarifying question (crop, location, plant age, spread, recent weather).
"""

def get_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)

def get_client() -> Groq | None:
    key = get_secret("GROQ_API_KEY")
    if not key:
        return None
    return Groq(api_key=key)

def image_to_data_url(image: Image.Image, max_side: int = 1600) -> str:
    """Resize and JPEG-encode image to reduce upload payload size."""
    img = image.convert("RGB")
    img.thumbnail((max_side, max_side))
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"

def parse_json_response(text: str) -> dict[str, Any]:
    """Parse model JSON, tolerating accidental markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The AI did not return the expected structured result.")
    return json.loads(cleaned[start:end + 1])

def analyse_image(client: Groq, image: Image.Image, language: str) -> dict[str, Any]:
    data_url = image_to_data_url(image)
    prompt = (
        f"Analyse this uploaded plant/crop image. Write all farmer-facing text "
        f"values and list items in {language}. Keep JSON keys exactly as specified. "
        "If evidence is insufficient, state uncertainty."
    )
    response = client.chat.completions.create(
        model=get_secret("GROQ_VISION_MODEL", DEFAULT_VISION_MODEL),
        messages=[
            {"role": "system", "content": SYSTEM_ANALYSIS},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ],
        temperature=0.2,
        max_completion_tokens=1800,
    )
    content = response.choices[0].message.content or ""
    result = parse_json_response(content)
    # Enforce no unsupported numeric confidence display.
    result["confidence"] = None
    return result

def chat_reply(client: Groq, question: str, language: str) -> str:
    assessment = st.session_state.get("assessment")
    context = json.dumps(assessment, ensure_ascii=False) if assessment else "No image assessment yet."
    history = st.session_state.get("chat_history", [])
    messages = [
        {"role": "system", "content": SYSTEM_CHAT + f"\nReply language: {language}."},
        {"role": "system", "content": "Current image assessment (unverified): " + context},
    ]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": question})
    response = client.chat.completions.create(
        model=get_secret("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        messages=messages,
        temperature=0.35,
        max_completion_tokens=900,
    )
    answer = response.choices[0].message.content or "Sorry, I could not prepare a response."
    history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
    st.session_state.chat_history = history[-20:]
    return answer

def show_list(title: str, values: Any, empty_text: str = "Not enough information from this image.") -> None:
    st.markdown(f"#### {title}")
    if isinstance(values, list) and values:
        for item in values:
            st.markdown(f"- {item}")
    elif isinstance(values, str) and values.strip():
        st.write(values)
    else:
        st.caption(empty_text)

st.set_page_config(page_title=APP_TITLE, page_icon="🌱", layout="wide")
st.markdown("""
<style>
:root { --green: #167447; }
.stApp { background: #f7fbf7; }
[data-testid="stHeader"] { background: rgba(247,251,247,.92); }
.hero { background: linear-gradient(120deg,#e3f4e8,#f5fbf4); padding: 1.25rem 1.5rem;
        border: 1px solid #cfe7d4; border-radius: 18px; margin-bottom: 1rem; }
.hero h1 { color: #145b38; margin: 0; }
.hero p { color: #355c45; margin: .35rem 0 0; }
div.stButton > button[kind="primary"] { background: #167447; border-color: #167447; }
div.stButton > button { border-radius: 10px; min-height: 2.8rem; }
.small-note { color: #53665a; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>🌱 CropSaathi AI</h1>'
    '<p>Your crop image screening and farming guidance assistant — built for Pakistan.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    language_label = st.selectbox("Response language / جواب کی زبان", list(LANGUAGES))
    language = LANGUAGES[language_label]
    st.caption("Choose the language for image findings and chat replies.")
    st.divider()
    st.markdown("**About CropSaathi AI**")
    st.caption("AI-generated results are preliminary screening guidance, not a confirmed diagnosis.")
    st.caption("Uploaded images and chat are kept in this browser session only; no app database is used.")
    st.caption("Model availability and free-tier limits are controlled by Groq and may change.")

client = get_client()
if client is None:
    st.warning("Groq API key is not configured. Add GROQ_API_KEY to `.streamlit/secrets.toml` or your environment, then restart the app.")
    st.code('GROQ_API_KEY = "gsk_your_key_here"', language="toml")

tab_scan, tab_chat, tab_help = st.tabs(["📷 Scan a crop", "💬 Ask CropSaathi", "ℹ️ How to use"])

with tab_scan:
    st.subheader("Upload a clear photo of the affected leaf")
    uploaded = st.file_uploader("Choose a crop / leaf image", type=["jpg", "jpeg", "png"],
                                help="Use a close, well-lit photo. Include the whole leaf and affected area.")
    if uploaded:
        if uploaded.size > MAX_IMAGE_MB * 1024 * 1024:
            st.error(f"Image is too large. Please upload an image smaller than {MAX_IMAGE_MB} MB.")
            st.stop()
        try:
            image = Image.open(uploaded)
            image.verify()
            uploaded.seek(0)
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded crop image", use_container_width=True)
            st.session_state.current_image = image
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("This image could not be opened. Please try a valid JPG or PNG file.")
            st.session_state.pop("current_image", None)
    else:
        st.session_state.pop("current_image", None)

    if st.button("🔍 Analyse Image", type="primary", disabled=(client is None or "current_image" not in st.session_state)):
        with st.spinner("CropSaathi AI is examining visible symptoms..."):
            try:
                result = analyse_image(client, st.session_state.current_image, language)
                st.session_state.assessment = result
                st.session_state.chat_history = []
                st.success("Image screening completed. Review the uncertainty and safety notes below.")
            except Exception as exc:
                st.error("Image analysis could not be completed.")
                st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
                st.info("Check your API key, model availability, internet connection, image size, and Groq account limits.")

    result = st.session_state.get("assessment")
    if result:
        st.divider()
        st.subheader("🌿 Crop assessment")
        left, right = st.columns(2)
        with left:
            st.metric("Possible crop", result.get("crop", "Unknown"))
            st.metric("Possible issue", result.get("possible_disease", "Not identified"))
        with right:
            st.metric("Image quality", result.get("image_quality", "Not assessed"))
            st.metric("Evidence support", result.get("crop_support", "Not assessed"))
        st.info("This is a preliminary AI assessment, not a laboratory or field-confirmed diagnosis. No calibrated confidence score is available, so none is shown.")
        st.markdown(f"**Assessment type:** {result.get('assessment', 'Unclear')}")
        st.markdown(f"**What the AI observed:** {result.get('explanation', 'No explanation returned.')}")
        show_list("Visible symptoms", result.get("observations"))
        show_list("Possible causes / contributing conditions", result.get("possible_causes"))
        show_list("Other possible explanations", result.get("other_explanations"))
        st.markdown(f"**Possible crop impact:** {result.get('crop_impact', 'Not established.')}")
        show_list("Immediate low-risk steps", result.get("immediate_steps"))
        show_list("Management approaches (not a confirmed prescription)", result.get("management_options"))
        show_list("Prevention and crop care", result.get("prevention"))
        show_list("When to contact an expert", result.get("when_to_escalate"))
        show_list("Limitations", result.get("limitations"))
        st.warning("Chemical safety: Do not spray based only on this AI result. No pesticide or dosage is prescribed. Confirm the problem with your local agriculture extension office or a qualified agronomist and follow current Pakistan-approved product labels.")
        if result.get("chemical_safety"):
            st.caption(result["chemical_safety"])

with tab_chat:
    st.subheader("Ask a follow-up question")
    if not client:
        st.info("Configure your Groq API key to enable the agricultural chat assistant.")
    if not st.session_state.get("assessment"):
        st.caption("For image-specific questions, scan a crop image first. You can still ask general crop-care questions.")
    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask about symptoms, causes, prevention or next steps...")
    if question and client:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Preparing a careful answer..."):
                try:
                    answer = chat_reply(client, question, language)
                    st.markdown(answer)
                except Exception as exc:
                    st.error(f"Chat request failed: {type(exc).__name__}: {exc}")
                    st.caption("Check the API key, selected model, internet connection and Groq rate limits.")

with tab_help:
    st.subheader("How to get a useful result")
    st.markdown("""
1. Photograph one affected leaf in natural daylight.
2. Keep the camera close enough to show spots, edges and discolouration.
3. Upload JPG, JPEG or PNG (maximum 8 MB).
4. Select **Analyse Image** and review the observations and limitations.
5. Ask follow-up questions in the chat tab.

**For a better field assessment:** tell the assistant the crop variety, district, plant age,
how quickly symptoms spread, recent rain/irrigation, and whether insects are visible.
Do not apply pesticides based only on an AI suggestion.
""")
    st.subheader("Known limitations")
    st.markdown("""
- One photo may not distinguish disease from nutrient deficiency, pest damage, chemical injury or weather stress.
- The model may miss mixed infections, early symptoms or regional crop varieties.
- Numeric confidence is intentionally not displayed because the model does not provide a calibrated diagnostic probability.
- The application does not verify pesticide registrations or provide chemical dosages.
- Groq model names, image limits, free usage quotas and availability can change.
""")

st.divider()
st.markdown('<p class="small-note">CropSaathi AI • Preliminary decision support only • For serious or spreading crop damage, contact a qualified local agricultural expert.</p>', unsafe_allow_html=True)
