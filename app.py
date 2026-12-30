"""Streamlit UI for FakeNewsDetector.

Run: PYTHONPATH=src streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from fake_news_detector.credibility import DISCLAIMER, analyze  # noqa: E402
from fake_news_detector.model import get_default_model  # noqa: E402

st.set_page_config(page_title="FakeNewsDetector", page_icon="📰")
st.title("FakeNewsDetector")
st.caption("Fake news & viral forward risk checker — English + Roman Urdu")
st.warning(DISCLAIMER)

text = st.text_area(
    "Headline, article ya WhatsApp forward yahan paste karen",
    height=160,
    placeholder="Masalan: Hairan kun khabar!!! ... share karen ...",
)
source = st.text_input("Source (optional) — idara, akhbar ya domain")

if st.button("Check karen", type="primary"):
    if not text.strip():
        st.error("Pehle kuch text likhen / paste karen.")
    else:
        result = analyze(text, source=source or None, model=get_default_model())
        label = {
            "likely_fake": "🔴 Likely fake-style — share na karen",
            "uncertain": "🟡 Uncertain — pehle tasdeeq karen",
            "likely_real": "🟢 Likely real-style — phir bhi source check karen",
        }[result.verdict]
        st.subheader(label)
        st.progress(result.fake_probability,
                    text=f"Fake probability: {result.fake_probability:.0%} "
                         f"(confidence {result.confidence:.0%}, language: {result.language})")
        st.write(f"**Roman Urdu summary:** {result.summary_roman_urdu}")
        st.write(f"**Share advice:** {result.share_advice}")
        st.subheader("Reasons / Wajuhaat")
        for reason in result.reasons:
            st.write(f"- {reason}")
        if result.top_tokens:
            st.subheader("Top contributing words")
            for token in result.top_tokens:
                direction = "fake ki taraf" if token["contribution"] > 0 else "real ki taraf"
                st.write(f"- `{token['token']}` ({direction}, {token['contribution']:+.3f})")
        st.subheader("Share karne se pehle — verification checklist")
        for item in result.checklist:
            st.checkbox(item, key=item)
        st.info(DISCLAIMER)
