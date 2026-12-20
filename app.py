"""PawSense — responsive Streamlit dashboard powered by the user's trained model.

Uses the real Teachable Machine TensorFlow.js export with the project's
NumPy/SciPy inference backend. This is not retraining; see START_UI_UPGRADE_MN.md.
"""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from tfjs_numpy import load_tfjs_export

st.set_page_config(
    page_title="PawSense • Animal Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "animal_model"
Image.MAX_IMAGE_PIXELS = 28_000_000
MAX_BYTES = 12 * 1024 * 1024
ICON = {"Cat": "🐱", "Dog": "🐶", "Bird": "🐦"}
DESCRIPTION = {"Cat": "Feline friend", "Dog": "Canine companion", "Bird": "Feathered friend"}

st.markdown("""
<style>
:root { --p-ink:#193047; --p-muted:#5f7383; --p-green:#207a74; }
.block-container { max-width:1190px; padding-top:1.35rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { border-right:1px solid #e8f0ef; }
.hero {
  padding:39px 42px 37px; border-radius:24px; position:relative;
  background: radial-gradient(circle at 91% 10%, rgba(171,244,207,.24) 0 12%, transparent 33%),
              linear-gradient(120deg,#14354a 0%,#174e54 62%,#257b72 100%);
  color:white; margin-bottom:19px; box-shadow:0 10px 32px rgba(22,62,69,.10);
}
.hero .eyebrow { font-size:.76rem; font-weight:700; letter-spacing:.17em; color:#baf6de; }
.hero h1 { font-size:clamp(2rem,3.4vw,3.3rem); line-height:1.12; letter-spacing:-.045em;
            color:white; margin:.65rem 0 .75rem; font-weight:780; }
.hero h1 span { color:#b8efd1; }
.hero p { max-width:670px; font-size:1.03rem; line-height:1.65; color:#ddf4ee; margin:0 0 17px; }
.hero .pills { display:flex; gap:9px; flex-wrap:wrap; }
.hero .pills span { background:rgba(255,255,255,.12); padding:6px 12px; border-radius:40px;
                    color:white; font-size:.79rem; border:1px solid rgba(255,255,255,.21); }
.mini-card { padding:16px 18px; border:1px solid #e1ebea; border-radius:16px;
             background:white; min-height:89px; margin-bottom:12px; }
.mini-card .animal-icon { float:right; font-size:1.8rem; line-height:1.3; }
.mini-card strong {display:block; color:#193047; font-size:1.01rem;}
.mini-card small { color:#718597; font-size:.77rem; }
.section-kicker { color:#18766f; font-size:.75rem; font-weight:750; letter-spacing:.12em; margin:14px 0 2px; }
.section-title { color:#193047; font-size:1.36rem; font-weight:760; margin:1px 0 12px; }
.result-card { padding:22px 24px; border-radius:19px; margin-bottom:15px;
               border:1px solid #d9e8e3; background:#f4fbf7; }
.result-card.unsure { background:#fffbef; border-color:#f7e7bb; }
.result-card .caption { color:#637b7a; font-size:.79rem; letter-spacing:.09em; font-weight:700; }
.result-card .name {font-size:clamp(1.55rem,3vw,2.25rem);font-weight:800;letter-spacing:-.04em;color:#174a46;margin:4px 0;}
.result-card.unsure .name {color:#8c6319;}
.result-card .sub {color:#577276;font-size:.9rem;}
.soft-note { background:#f2f8fb; border:1px solid #dae7ed; border-radius:12px;
             padding:13px 16px; color:#456274; font-size:.88rem; line-height:1.55; }
.small-footer {text-align:center;color:#718594;font-size:.8rem;margin-top:22px;}
/* Keeps native accessible widgets; aesthetics are mostly official Streamlit theme. */
@media (max-width:720px){.hero{padding:25px 24px}.mini-card{min-height:70px}}
</style>
<div class="hero">
  <div class="eyebrow">PAWSENSE · CLASSROOM AI PROJECT</div>
  <h1>Meet your animal <span>identifier.</span></h1>
  <p>Choose a photo, see what your trained AI thinks, and explore how confident it is. Designed to be simple, honest, and fun.</p>
  <div class="pills"><span>📷 Photo upload</span><span>🐱 Cat · 🐶 Dog · 🐦 Bird</span><span>🔒 Session-only photos</span></div>
</div>
""", unsafe_allow_html=True)


def model_signature(folder: Path) -> str:
    """Changing the exported model reloads weights without stale cached results."""
    return "|".join(
        f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
        for p in (folder / "model.json", folder / "metadata.json", folder / "weights.bin")
    )


@st.cache_resource(show_spinner="Loading the trained animal model…")
def cached_model(folder: str, signature: str):
    return load_tfjs_export(folder)


try:
    signature = model_signature(MODEL_DIR)
    model, labels, metadata = cached_model(str(MODEL_DIR), signature)
except Exception as exc:
    st.error("Cannot open the trained model. Make sure animal_model/ contains model.json, weights.bin and metadata.json.")
    with st.expander("Error details"):
        st.exception(exc)
    st.stop()


for key, initial in {
    "history": [],
    "current_image": None,
    "current_origin": None,
    "current_filename": None,
    "current_request_id": 0,
    "previous_request_id": None,
    "session_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = initial


with st.sidebar:
    st.markdown("### 🐾 PawSense controls")
    st.caption("Change when the app should say it isn't sure.")
    threshold = st.slider(
        "Minimum confidence", min_value=0.40, max_value=0.99,
        value=0.70, step=0.01, format="%.2f",
        help="A classroom demonstration setting, not a validated accuracy guarantee.",
    )
    margin = st.slider(
        "Minimum gap between top two classes", min_value=0.0, max_value=0.40,
        value=0.15, step=0.01, format="%.2f",
        help="If the top two scores are close, the app also says Not sure. This is a heuristic, not retraining.",
    )
    st.caption("These controls affect what the app displays. They do **not** improve or retrain the model.")
    st.divider()
    st.markdown("#### What the AI knows")
    for label in labels:
        st.write(f"{ICON.get(label,'🔎')}  {label}")
    st.divider()
    st.markdown("#### How to improve accuracy")
    st.caption("Add varied photos to each class in Teachable Machine → Train again → Export a NEW model ZIP → replace the model files in this app.")
    st.divider()
    st.caption("⚠️ A high score does not prove a correct prediction. Never upload sensitive personal photos.")


cards = st.columns(3, gap="medium")
for col, label in zip(cards, labels):
    with col:
        st.markdown(
            '<div class="mini-card"><span class="animal-icon">'+ICON.get(label,'🔎')+'</span>'
            '<strong>'+escape(label)+'</strong><small>'+escape(DESCRIPTION.get(label,'Animal class'))+'</small></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-kicker">GET STARTED</div><div class="section-title">Choose how to identify an animal</div>', unsafe_allow_html=True)
upload_tab, camera_tab, info_tab = st.tabs(["📁 Upload a picture", "📸 Use your camera", "🧠 About the model"])


def submit_photo(upload, source: str) -> None:
    if upload is None:
        return
    photo_bytes = upload.getvalue()
    if len(photo_bytes) > MAX_BYTES:
        st.error("The image is too large. Please choose a photo under 12 MB.")
        return
    st.session_state.current_image = photo_bytes
    st.session_state.current_origin = source
    st.session_state.current_filename = getattr(upload, "name", "camera-photo.jpg")
    st.session_state.current_request_id += 1
    st.session_state.session_result = None


with upload_tab:
    uploader, upload_help = st.columns([1.45, 1], gap="large")
    with uploader:
        photo = st.file_uploader("Choose a JPG, PNG, or WebP image", type=["jpg", "jpeg", "png", "webp"], key="photo_upload")
        if st.button("✨ Identify this animal", disabled=photo is None, type="primary", key="analyze_upload"):
            submit_photo(photo, "Upload")
    with upload_help:
        st.markdown("**For clearer predictions**")
        st.markdown("- Show **one animal** clearly.\n- Include its head and body.\n- Avoid extreme crops and dark photos.\n- Try different breeds and backgrounds when testing.")
        st.caption("Tip: Your selected photo is processed only when you press Identify.")

with camera_tab:
    camera_col, camera_help = st.columns([1.45, 1], gap="large")
    with camera_col:
        snap = st.camera_input("Capture a photo", key="photo_camera")
        if st.button("✨ Identify camera photo", disabled=snap is None, type="primary", key="analyze_camera"):
            submit_photo(snap, "Camera")
    with camera_help:
        st.markdown("**Camera tips**")
        st.markdown("- Use good lighting.\n- Keep your subject in the center.\n- Avoid motion blur.")
        st.caption("Your browser may ask permission to use the camera.")

with info_tab:
    st.markdown("""
**What was trained?** A Google Teachable Machine image classifier with exactly **Cat, Dog, Bird** classes. The export has the model weights and labels, but does not include the training pictures or verified training counts.

**What can go wrong?** There is no "Other" category. An unrelated image can still receive a high Cat/Dog/Bird score. Lighting, pose, breed, background and limited training variety can cause mistakes.

**How are results displayed?** The app shows **Not sure** if confidence is below the selected minimum, or if the top two class scores are too close. Both values are user-chosen heuristics — they are not a guarantee of correctness.

**What happens to photos?** The app uses uploads for inference during this session. It does not intentionally save photos to local files or call an external image-recognition API. The server still processes the uploaded bytes.

**Model technology:** Teachable Machine TensorFlow.js export (MobileNetV2 features), executed in Python with NumPy/SciPy. The input is cropped/resized to **224 × 224 RGB**. This app is for education, not veterinary, wildlife safety, or clinical use.

**Evaluation:** An independent held-out labeled test set is required to claim accuracy. Adding photos to `test_images/` only measures performance; it does **not** train the model.
    """)


image_bytes = st.session_state.current_image
if image_bytes is None:
    st.markdown("<div class='soft-note'>🌿 <strong>Your result will appear here.</strong> Upload or capture a photo, then press Identify to see the prediction and a transparent class-by-class breakdown.</div>", unsafe_allow_html=True)
else:
    st.divider()
    st.markdown('<div class="section-kicker">YOUR RESULT</div><div class="section-title">What does the AI see?</div>', unsafe_allow_html=True)
    try:
        raw_img = Image.open(BytesIO(image_bytes))
        raw_img.load()
        if raw_img.format not in ("JPEG", "PNG", "WEBP"):
            raise UnidentifiedImageError("Unsupported file contents")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("That file is not a valid JPG, PNG or WebP image. Please choose another picture.")
        st.stop()

    unique_key = (sha256(image_bytes).hexdigest(), signature)
    if st.session_state.get("session_result_key") != unique_key:
        with st.spinner("Analyzing with your trained model…"):
            try:
                pred = np.asarray(model.predict(raw_img), dtype=float)
            except Exception as exc:
                st.error("Prediction failed. Check that the exported model files are complete.")
                with st.expander("Technical details"):
                    st.exception(exc)
                st.stop()
        st.session_state.session_result = pred
        st.session_state.session_result_key = unique_key
    scores = st.session_state.session_result
    if scores is None or len(scores) != len(labels):
        st.error("The model returned an unexpected number of classes.")
        st.stop()
    ranking = list(np.argsort(scores)[::-1])
    winner, runner_up = ranking[0], ranking[1]
    confidence = float(scores[winner]); gap = confidence - float(scores[runner_up])
    confident = confidence >= threshold and gap >= margin
    chosen_label = labels[winner] if confident else "Not sure"
    confidence_issue = confidence < threshold
    gap_issue = gap < margin

    image_col, result_col = st.columns([1.05, 1], gap="large")
    with image_col:
        st.image(raw_img, caption=f"Your photo · {st.session_state.current_origin}", width="stretch")
    with result_col:
        show_name = f"{ICON.get(chosen_label, '🤔')} {chosen_label}"
        card_style = "result-card" if confident else "result-card unsure"
        subtitle = "Highest model score — verify the image yourself" if confident else "The model isn't certain enough to decide"
        st.markdown(
            f'<div class="{card_style}"><div class="caption">PREDICTION</div>'
            f'<div class="name">{escape(show_name)}</div><div class="sub">{escape(subtitle)}</div></div>',
            unsafe_allow_html=True,
        )
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Top score", f"{confidence:.1%}")
        metric_b.metric("Lead over 2nd", f"{gap:.1%}")
        if not confident:
            reasons = []
            if confidence_issue:
                reasons.append(f"top score is below {threshold:.0%}")
            if gap_issue:
                reasons.append(f"top-two difference is below {margin:.0%}")
            st.warning("Not sure: " + " and ".join(reasons) + ".")
        else:
            st.success(f"The model predicts **{labels[winner]}**. This is not proof of correctness.")
        st.markdown("**Scores for each class**")
        for idx in ranking:
            st.progress(min(1.0,max(0.0,float(scores[idx]))), text=f"{ICON.get(labels[idx],'🔍')} {labels[idx]}  ·  {scores[idx]:.1%}")
        st.caption("Scores are produced by this model. They are not calibrated real-world probabilities.")

    if st.session_state.previous_request_id != st.session_state.current_request_id:
        st.session_state.history.insert(0, {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Source": st.session_state.current_origin,
            "Model answer": labels[winner],
            "Displayed result": chosen_label,
            "Top score (%)": round(confidence * 100, 1),
            "Cat (%)": round(float(scores[labels.index("Cat")]) * 100, 1),
            "Dog (%)": round(float(scores[labels.index("Dog")]) * 100, 1),
            "Bird (%)": round(float(scores[labels.index("Bird")]) * 100, 1),
            "Feedback": "",
            "Actual class": "",
        })
        st.session_state.history = st.session_state.history[:50]
        st.session_state.previous_request_id = st.session_state.current_request_id

    st.markdown("#### Help us evaluate the app")
    st.caption("Your answer is saved only in this browser session and does NOT retrain the model.")
    fb_col, fb_class_col, fb_button_col = st.columns([1,1,1],gap="medium")
    with fb_col:
        feedback = st.selectbox("Was it correct?", ["Choose…", "Yes", "No", "Unsure"], key="pred_feedback")
    with fb_class_col:
        actual = st.selectbox("Actual animal", ["Choose…", *labels, "Other"], key="pred_actual")
    with fb_button_col:
        st.write(" ")
        if st.button("Save feedback", key="save_feedback"):
            if feedback == "Choose…":
                st.warning("Please choose Yes, No or Unsure first.")
            else:
                if st.session_state.history:
                    st.session_state.history[0]["Feedback"] = feedback
                    st.session_state.history[0]["Actual class"] = "" if actual == "Choose…" else actual
                st.success("Saved in this session. It does not change the trained model.")

st.divider()
with st.expander("🕘 See prediction history and export CSV"):
    if st.session_state.history:
        history_frame = pd.DataFrame(st.session_state.history)
        st.dataframe(history_frame, hide_index=True, width="stretch")
        st.download_button(
            "Download session predictions (.csv)",
            data=history_frame.to_csv(index=False).encode("utf-8-sig"),
            file_name="pawsense_prediction_history.csv",
            mime="text/csv",
        )
        if st.button("Clear prediction history", key="clear_history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No results yet. Try your first animal photo above.")

st.markdown('<div class="small-footer">🐾 PawSense · AI Animal Classifier · Artificial Intelligence & Cloud Applications · Educational demonstration</div>',unsafe_allow_html=True)
