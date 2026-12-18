# CropSaathi AI

AI-assisted crop image screening and multilingual farming guidance for Pakistani farmers.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Configure `GROQ_API_KEY` and optionally `GROQ_VISION_MODEL` / `GROQ_CHAT_MODEL` in `.streamlit/secrets.toml`. See `SETUP_GUIDE.md` for full local setup, GitHub and Streamlit Community Cloud deployment instructions.

**Important:** Results are preliminary AI screening, not confirmed diagnoses. The prototype does not provide pesticide dosages or a calibrated confidence score and has not been field-validated.
