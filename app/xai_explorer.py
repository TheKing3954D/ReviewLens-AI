"""Loopback ReviewLens XAI Explorer. Run through launch_xai.py."""

from pathlib import Path
from threading import Lock
import csv

import altair as alt
import streamlit as st

from reviewlens.explain.explorer import Explorer, MAX_TEXT, markup, parse_batch
from reviewlens.explain.explorer_export import CSS, complete_batch, exports, resume_batch
from reviewlens.explain.phase5 import digest, read, sha256_file

COHORT = Path("reports/results/task13b/unseen-review-cohort.json")
CHECKPOINT = Path("artifacts/task13b/app-batches")
METHODS = {"SHAP": ("shap",), "LIME": ("lime",), "Both": ("shap", "lime")}
MODELS = {"Logistic Regression": "lr", "DistilBERT": "bert"}


@st.cache_resource
def engine(device):
    return Explorer(device), Lock()


def run(engine_and_lock, text, model, methods):
    engine, lock = engine_and_lock
    with lock:
        return engine.analyse(text, model, methods)


def display_predictions(result):
    st.metric(
        "Predicted rating",
        f"{result['rating']} / 5 stars",
        f"{result['predicted_probability']:.1%} predicted-class probability",
        delta_color="off",
    )
    data = [{"rating": str(i), "probability": p} for i, p in enumerate(result["probabilities"], 1)]
    chart = (
        alt.Chart(alt.Data(values=data))
        .mark_bar(color="#486d91")
        .encode(
            x=alt.X("rating:N", title="Rating"),
            y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption(f"Inference {result['inference_seconds']:.3f} s")
    if result["truncated"]:
        note = (
            "DistilBERT used a truncated 256-token input."
            if result["model"] == "bert"
            else "Logistic regression used the whole review. Shared explanation groups cover the visible DistilBERT prefix only."
        )
        st.warning(note)


def display(result):
    display_predictions(result)
    sections = st.columns(len(result["methods"]))
    for box, (method, item) in zip(sections, result["methods"].items(), strict=True):
        with box:
            st.subheader(method.upper())
            st.markdown(
                CSS
                + markup(
                    result["text"],
                    item["support"] + item["oppose"],
                    result["visible_end"],
                    result["truncated"],
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "Green supports the shown rating. Red opposes it. Colour does not encode customer sentiment."
            )
            st.write(item["summary"])
            ranked = item["support"] + item["oppose"]
            plot = [
                {
                    "feature": f"{x['start']} · {x['phrase'][:60]}",
                    "value": x["attribution"],
                    "direction": "Support" if x["attribution"] > 0 else "Oppose",
                }
                for x in ranked
            ]
            chart = (
                alt.Chart(alt.Data(values=plot))
                .mark_bar()
                .encode(
                    x=alt.X("value:Q", title=item["output_space"]),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(domain=["Support", "Oppose"], range=["#198459", "#b34e46"]),
                    ),
                )
            )
            st.altair_chart(chart, width="stretch")
            for name in ("support", "oppose"):
                st.write("Supporting terms" if name == "support" else "Opposing terms")
                st.dataframe(item[name], hide_index=True, width="stretch")
            st.caption(
                f"Explanation {item['seconds']:.3f} s • seed {item['seed']} • {item['unique_inputs']} model inputs"
            )
            with st.expander("Diagnostic details"):
                st.json(
                    {
                        k: v
                        for k, v in item.items()
                        if k not in {"support", "oppose", "source_groups", "summary"}
                    }
                )
    if len(result["methods"]) == 2:
        st.caption(
            "SHAP logit contributions and LIME probability coefficients use different scales."
        )
    with st.expander("Explanation configuration"):
        st.json(result["configuration"])


def download(items):
    for label, (name, data, mime) in exports(items).items():
        st.download_button(label, data, file_name=name, mime=mime, key="download" + label)


def batch(device, model, methods):
    file = st.file_uploader("CSV containing id,text", type=["csv"], max_upload_size=2)
    st.caption(
        "At most 20 reviews. Completed rows are saved privately on this Mac. Reload the same CSV and settings to resume."
    )
    if not file:
        return
    try:
        items = parse_batch(file.getvalue())
    except (ValueError, UnicodeError, csv.Error) as exc:
        st.error(str(exc))
        return
    binding = digest(
        [
            items,
            device,
            model,
            methods,
            sha256_file(Path("artifacts/task12/locked.json")),
            sha256_file(Path("src/reviewlens/explain/explorer.py")),
        ]
    )
    folder = CHECKPOINT / binding
    try:
        prior = resume_batch(folder, items, model)
    except (ValueError, OSError, KeyError) as exc:
        st.error(str(exc))
        return
    progress = st.progress(len(prior) / len(items), text=f"{len(prior)} of {len(items)} saved")
    if len(prior) < len(items) and st.button("Process or resume batch", type="primary"):
        try:
            service = engine(device)
            for i, result in complete_batch(
                folder, items, model, lambda text: run(service, text, model, methods)
            ):
                prior[i] = result
                progress.progress(
                    len(prior) / len(items), text=f"{len(prior)} of {len(items)} saved"
                )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    if prior:
        ordered = [prior[i] for i in sorted(prior)]
        st.dataframe(
            [
                {"id": r["id"], "rating": r.get("rating"), "status": r.get("error", "Complete")}
                for r in ordered
            ]
        )
        download(ordered)


def main():
    st.set_page_config(page_title="ReviewLens XAI Explorer", page_icon="🔎", layout="wide")
    st.title("ReviewLens XAI Explorer")
    st.caption("Local analysis with frozen rating models")
    model = MODELS[st.sidebar.selectbox("Model", list(MODELS))]
    methods = METHODS[st.sidebar.selectbox("Explanation", ("Both", "SHAP", "LIME"))]
    device = st.sidebar.selectbox("Compute device", ("cpu", "mps"))
    mode = st.radio("Work mode", ("Single or compare", "CSV batch"), horizontal=True)
    if mode == "CSV batch":
        batch(device, model, methods)
        return
    examples = {
        r["id"] + " · " + r["scenario"].replace("_", " "): r["text"]
        for r in read(COHORT)["reviews"]
    }
    example = st.selectbox("Example review", ["Write a review", *examples])
    text = st.text_area(
        "Review text",
        value=examples.get(example, ""),
        key="original-" + example,
        max_chars=MAX_TEXT,
        height=180,
    )
    compare = st.checkbox("Compare with a modified review")
    edited = st.text_area("Modified review", max_chars=MAX_TEXT, height=150) if compare else None
    key = (text, edited, model, methods, device)
    if st.button("Analyse", type="primary"):
        st.session_state.pop("single", None)
        try:
            service = engine(device)
            result = [run(service, text, model, methods)]
            if compare:
                result.append(run(service, edited, model, methods))
            st.session_state["single"] = (key, result)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    saved = st.session_state.get("single")
    if saved and saved[0] == key:
        if len(saved[1]) == 1:
            display(saved[1][0])
        else:
            st.subheader("Original versus modified")
            for column, label, result in zip(
                st.columns(2), ("Original", "Modified"), saved[1], strict=True
            ):
                with column:
                    st.write(label)
                    # Streamlit permits one nested column level in the main page.
                    display(result)


if __name__ == "__main__":
    main()
