"""Streamlit glue shared by the dashboard pages: picking a run, caching its replay."""

from __future__ import annotations

import streamlit as st

from backtester.config import load_settings
from backtester.dashboard.replay import Replay, RunInfo, list_runs, replay_run

NO_RUNS = (
    "No walk-forward runs logged yet. Run one, then reload this page:\n\n"
    "```bash\npython -m backtester.validate EURUSD 4h\n```"
)


@st.cache_resource(show_spinner="Replaying the run's folds...", max_entries=8)
def _replay(run_id: str, data_root: str, _run: RunInfo) -> Replay:
    return replay_run(_run, load_settings())


def runs() -> list[RunInfo]:
    found = list_runs(load_settings())
    if not found:
        st.info(NO_RUNS)
        st.stop()
    return found


def run_picker() -> None:
    """Sidebar select box for the run; every page reads the choice from session state."""
    found = runs()
    labels = {r.run_id: r.label for r in found}
    if st.session_state.get("run_id") not in labels:
        st.session_state["run_id"] = found[0].run_id
    st.sidebar.selectbox("Walk-forward run", list(labels), format_func=labels.get, key="run_id")


def current_run() -> RunInfo:
    """The selected run (newest if none chosen)."""
    found = runs()
    rid = st.session_state.get("run_id")
    return next((r for r in found if r.run_id == rid), found[0])


def current_replay() -> Replay:
    """The selected run, replayed; shows any replay warnings."""
    run = current_run()
    settings = load_settings()
    rep = _replay(run.run_id, str(settings.data_root), run)
    for w in rep.warnings:
        st.warning(w, icon=":material/warning:")
    for n in rep.notes:
        st.caption(n)
    return rep
