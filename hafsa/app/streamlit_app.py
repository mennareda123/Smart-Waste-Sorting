"""Smart Waste Sorting: the screen. The logic is in inference.py.

Run from the repo root:
    streamlit run hafsa/app/streamlit_app.py
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
REPO = APP_DIR.parents[1]
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(REPO))          # so `import salma...` / `import shahd...` work when they exist

import inference as inf  # noqa: E402

PURPLE = "#a855f7"
LAVENDER = "#d8b4fe"

st.set_page_config(page_title="Smart Waste Sorting", page_icon="♻️", layout="wide")

STYLE = """
<style>
/* page background: deep navy with a soft purple glow at the top */
.stApp {
  background:
    radial-gradient(900px 500px at 15% -10%, rgba(168,85,247,0.22), transparent 60%),
    radial-gradient(700px 400px at 100% 0%, rgba(217,70,239,0.14), transparent 55%),
    linear-gradient(170deg, #0d0a24 0%, #15103a 55%, #0b0a1f 100%);
}
/* sidebar */
section[data-testid="stSidebar"] > div {
  background: linear-gradient(180deg, #161042 0%, #0f0b2c 100%);
  border-right: 1px solid rgba(168,85,247,0.25);
}
/* hero banner, like the purple header in the reference */
.hero {
  background: linear-gradient(135deg, #6d28d9 0%, #a21caf 55%, #c026d3 100%);
  border-radius: 22px;
  padding: 26px 32px;
  margin: 4px 0 22px 0;
  box-shadow: 0 10px 40px rgba(168,85,247,0.35);
}
.hero h1 { color: #ffffff; margin: 0; font-size: 2.3rem; letter-spacing: 0.3px; }
.hero p { color: rgba(255,255,255,0.85); margin: 8px 0 0 0; font-size: 1.02rem; }
.chip {
  display: inline-block; margin: 12px 8px 0 0; padding: 5px 14px;
  border-radius: 999px; font-size: 0.85rem; color: #fff;
  background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
}
/* metric cards with a glow, like the stat cards in the reference */
div[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(168,85,247,0.18), rgba(255,255,255,0.03));
  border: 1px solid rgba(168,85,247,0.40);
  border-radius: 18px;
  padding: 16px 20px;
  box-shadow: 0 0 26px rgba(168,85,247,0.25);
}
div[data-testid="stMetricValue"] { color: #e9d5ff; text-shadow: 0 0 14px rgba(192,132,252,0.7); }
div[data-testid="stMetricLabel"] p { color: #c4b5fd; }
/* tabs: a purple pill for the active one */
div[data-baseweb="tab-list"] { gap: 8px; border-bottom: none !important; }
button[data-baseweb="tab"] {
  border-radius: 999px !important; padding: 8px 18px !important;
  background: rgba(255,255,255,0.05); border: 1px solid rgba(168,85,247,0.25) !important;
  color: #cbd5e1 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #7c3aed, #c026d3) !important;
  color: #ffffff !important; border-color: transparent !important;
  box-shadow: 0 0 18px rgba(168,85,247,0.5);
}
div[data-baseweb="tab-highlight"] { display: none !important; }
/* images and tables get rounded corners */
img { border-radius: 16px; }
div[data-testid="stTable"] table { border-radius: 14px; overflow: hidden; }
/* info, warning, error boxes */
div[data-testid="stAlert"] { border-radius: 16px; }
/* the purple slider knob */
div[data-testid="stSlider"] [role="slider"] { background-color: #c026d3 !important; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

try:
    config = inf.load_config()
except Exception as error:  # the app cannot run at all without the config
    st.error(f"Could not read shared/config.yaml: {error}")
    st.stop()

active = config["active_model"]

st.markdown(
    f"""
    <div class="hero">
      <h1>♻️ Smart Waste Sorting</h1>
      <p>Find every piece of waste in a photo, name its type, and count what got sorted.</p>
      <span class="chip">Classifier: {active}</span>
      <span class="chip">Data: TACO + Garbage Classification</span>
      <span class="chip">7 classes</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    st.write("Classifier, set in `shared/config.yaml`:")
    st.code(f"active_model: {active}")
    detector_cutoff = st.slider("Detector confidence cutoff", 0.05, 0.90, 0.25, 0.05,
                                help="Boxes below this score are not counted. The report uses 0.25.")


@st.cache_resource(show_spinner="Loading the classifier...")
def get_classifier(name):
    return inf.load_classifier(name)


def show_weights_missing(error):
    st.error(
        f"The configured model is **{error.name}**, but its weights are not in the repo yet.\n\n"
        f"Expected file: `{error.path.relative_to(REPO)}`\n\n"
        "Ask the owner of that model for `best.pt` and put it in that folder. "
        "Nothing in the code needs to change."
    )


def get_image(key):
    source = st.radio("Photo source", ["Upload a photo", "Use the camera"], horizontal=True, key=key + "_src")
    if source == "Upload a photo":
        picked = st.file_uploader("JPG, PNG, WEBP or BMP", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                  key=key + "_file")
    else:
        picked = st.camera_input("Take a photo", key=key + "_cam")
    return Image.open(picked).convert("RGB") if picked is not None else None


tab_one, tab_many = st.tabs(["What kind of waste is this?", "Several items in one photo"])

with tab_one:
    image = get_image("single")
    if image is None:
        st.info("Upload a photo or take one with the camera.")
    else:
        try:
            clf = get_classifier(active)
        except inf.WeightsMissing as error:
            show_weights_missing(error)
        except Exception as error:
            st.error(f"Could not load the {active} classifier: {error}")
        else:
            label, confidence, probs = inf.classify(clf, image)
            left, right = st.columns(2)
            left.image(image, caption="Your photo", use_container_width=True)
            right.metric("Predicted waste type", label, f"{confidence:.1%} confident")
            right.bar_chart(pd.Series(probs, name="probability"), color=PURPLE)
            heatmap = inf.gradcam_overlay(clf, image)
            if heatmap is not None:
                right.image(heatmap, caption="Grad-CAM: the part of the photo the model looked at",
                            use_container_width=True)
            st.caption(f"Classifier: {active}")

with tab_many:
    image = get_image("multi")
    detector_path, kind = inf.find_detector()
    if image is None:
        st.info("Upload a photo or take one with the camera.")
    elif detector_path is None:
        st.warning(
            "No detector weights yet. The app looks for `shared/models/yolo_seg/best.pt` "
            "(YOLOv8-seg) first, then `shared/models/yolo/best.pt` (Mai's boxes)."
        )
    else:
        try:
            clf = get_classifier(active)
        except inf.WeightsMissing as error:
            show_weights_missing(error)
        except Exception as error:
            st.error(f"Could not load the {active} classifier: {error}")
        else:
            try:
                with st.spinner("Finding and naming every item..."):
                    items = inf.analyze(image, clf, detector_path, conf=detector_cutoff)
            except ImportError:
                st.error("ultralytics is not installed. Run: pip install -r hafsa/requirements.txt")
            else:
                st.image(inf.draw(image, items), use_container_width=True)
                mode = "outlines (YOLOv8-seg)" if kind == "seg" else "boxes only"
                st.caption(f"Detector: {mode} | Classifier: {active}")
                if not items:
                    st.info("Nothing found above the confidence cutoff.")
                else:
                    counts = Counter(item.waste for item in items)
                    table = pd.DataFrame(
                        [{"waste type": name, "items": counts[name]} for name in clf.classes if counts[name]]
                    )
                    table.loc[len(table)] = {"waste type": "TOTAL", "items": int(table["items"].sum())}
                    st.table(table.set_index("waste type"))
