# CropSaathi AI — Setup & Deployment Guide

## 1. What this starter application does

- Uploads JPG/JPEG/PNG images and previews them.
- Sends the image itself to a Groq vision model (not a text-only model).
- Requests structured, cautious observations and farmer guidance.
- Provides English, Urdu and Roman Urdu response selection.
- Provides a Groq-powered follow-up chat that uses the current assessment and recent session chat.
- Keeps the assessment and chat in Streamlit session state; it does not create a database or permanent image store.
- Does not show a numeric confidence score because the model does not provide a calibrated diagnostic probability.
- Does not prescribe pesticide brands or dosages.

This is a hackathon prototype, not a validated plant-disease diagnostic system. It has not been field-validated against Pakistani crop samples.

## 2. Files

```text
CropSaathi-AI/
├── app.py
├── requirements.txt
├── README.md
└── .streamlit/
    └── secrets.toml   # local only; do not commit
```

## 3. Install locally (Windows)

1. Install Python 3.10 or later from https://www.python.org/downloads/ . During setup, select **Add Python to PATH**.
2. Create a folder named `CropSaathi-AI` and put `app.py` and `requirements.txt` in it.
3. Open Command Prompt in that folder.
4. Create and activate a virtual environment:

```bat
py -m venv .venv
.venv\Scripts\activate
```

5. Install dependencies:

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Obtain a Groq API key

1. Open https://console.groq.com/ and create/sign in to your account.
2. Open the API Keys section in the Groq Console.
3. Create a key, copy it once, and keep it private. Do not paste it into `app.py`, GitHub, screenshots or public chat.
4. Check the Groq model catalogue and your account's model availability/limits before deployment.

The app's default vision model is `qwen/qwen3.8-27b`, the Groq vision-capable model documented at the time this starter was prepared. Default chat model: `llama-3.3-70b-versatile`. Model availability can change; if either is unavailable in your account, replace it with an available model from the Groq Console that supports the required capability. The image model must explicitly support image input.

## 5. Configure the key locally

Create a folder named `.streamlit` in the project folder. Inside it, create `secrets.toml`:

```toml
GROQ_API_KEY = "gsk_your_real_key"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"
```

Run:

```bat
streamlit run app.py
```

Streamlit opens the app in your browser, usually at `http://localhost:8501`.

Alternative: set `GROQ_API_KEY` as an environment variable before running Streamlit. The app reads either Streamlit Secrets or the environment.

## 6. How image analysis works

1. Pillow opens and validates the uploaded image.
2. The app converts it to RGB, resizes its longest side to at most 1600 pixels and encodes it as a JPEG data URL.
3. The Groq SDK sends a multimodal message containing text plus an `image_url` data URL to the configured vision model.
4. The model is asked for structured JSON: crop, possible issue, observations, alternatives, management, prevention and limitations.
5. The app parses the JSON and deliberately forces `confidence` to null. A language model's self-reported confidence is not a calibrated probability.
6. The result is shown in the dashboard. The chat model receives the current assessment as context.

The uploaded image is sent to Groq for inference. Do not upload images containing private people, location metadata you do not wish to share, or other sensitive information.

## 7. GitHub

1. Create/sign in at https://github.com/.
2. Create a new repository named `CropSaathi-AI`.
3. Add `app.py`, `requirements.txt` and `README.md`.
4. Do **not** upload `.streamlit/secrets.toml`, `.venv`, or any API key.
5. Recommended `.gitignore`:

```gitignore
.venv/
__pycache__/
.streamlit/secrets.toml
.env
```

You can upload files through GitHub's **Add file → Upload files** interface, or use Git:

```bat
git init
git add app.py requirements.txt README.md .gitignore
git commit -m "Initial CropSaathi AI app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/CropSaathi-AI.git
git push -u origin main
```

## 8. Deploy to Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in using GitHub.
2. Choose **Create app** and select your `CropSaathi-AI` repository, `main` branch and `app.py`.
3. Open **Advanced settings / Secrets** before deploying (or add secrets in the app's settings after creation).
4. Add:

```toml
GROQ_API_KEY = "gsk_your_real_key"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"
```

5. Save and deploy. Never place the key in GitHub source code.
6. If deployment fails, inspect the Streamlit app logs for the missing dependency or model/API error.

## 9. Test plan

Test with clear, permission-to-use crop images:
- Healthy leaf as a baseline.
- A leaf with obvious visible spotting.
- Yellowing/deficiency-like symptoms.
- Pest-chewed leaf.
- Blurry or very dark image.
- Non-plant image.
- Different crop types (for example cotton, wheat, rice, tomato or chilli).

For each test, record whether the model correctly says what is visible, whether it expresses uncertainty, and whether it avoids unsupported pesticide claims. Do not treat a plausible answer as proof of diagnostic accuracy. For a hackathon demo, show the same images to a local agriculture expert and document disagreements.

## 10. Troubleshooting

| Problem | What to check |
|---|---|
| Missing API key | Check `.streamlit/secrets.toml` spelling and restart Streamlit. |
| Authentication error | Create a new key in Groq Console; ensure no extra spaces or quotes were copied into the value. |
| Model not found / unavailable | Check current Groq model catalogue and set `GROQ_VISION_MODEL` or `GROQ_CHAT_MODEL` to a model available to your account. Vision model must support image input. |
| 429 / rate limit | Wait, reduce repeated requests, check account quota and current Groq limits. |
| Image too large | Upload an image under 8 MB. |
| Invalid image | Re-save as JPG or PNG and try again. |
| JSON parsing error | Retry with a clearer image; model output may occasionally fail to follow the requested schema. |
| Urdu output issues | Try again or ask the assistant to simplify/rephrase; language quality can vary by model. |
| Streamlit Cloud build error | Check Python/runtime and dependency logs; verify requirements are valid. |

## 11. Safety and next improvements

Before real-world use, involve Pakistani agriculture extension specialists to validate the prompts and advice by crop, district and season. Add a curated, expert-approved local treatment protocol only after validating its source, crop/disease applicability, registration status and label directions. This prototype intentionally does not make pesticide recommendations.

Potential future improvements for a hackathon (not included): collect expert-labelled local test images with consent; run a documented evaluation; add district/crop/plant-age fields; add a feedback button; and create a privacy notice. Do not claim model accuracy without a representative test set and measured results.
