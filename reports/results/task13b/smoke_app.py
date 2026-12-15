"""Exercise Streamlit widgets using actual frozen models and source-aligned explanations."""

import sys
from pathlib import Path

sys.path.append(str(Path("artifacts/task13b/deps").resolve()))

from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app/xai_explorer.py", default_timeout=60).run()
assert not app.exception
next(w for w in app.selectbox if w.label == "Example review").select_index(1).run()
app.button[0].click().run()
assert not app.exception and len(app.metric) == 1 and "stars" in app.metric[0].value, [
    x.value for x in app.error
]
assert {w.value for w in app.subheader} == {"SHAP", "LIME"}
assert len(app.dataframe) == 4
app.sidebar.selectbox[0].select("DistilBERT").run()
app.checkbox[0].check().run()
app.text_area[1].input("The gnocchi was cold and staff ignored the dietary request.").run()
app.button[0].click().run()
assert not app.exception and len(app.metric) == 2
assert {w.value for w in app.subheader} >= {"SHAP", "LIME", "Original versus modified"}
next(w for w in app.selectbox if w.label == "Example review").select_index(2).run()
assert len(app.metric) == 0
print(
    "PASS: actual Streamlit AppTest, two frozen models, both explanations, repeat submissions, original/modified comparison"
)
