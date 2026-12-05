"""SensorRecover workspace and shared dataset selection."""

from hashlib import sha256
from time import monotonic

import streamlit as st

from data_processing.data_loader import SAMPLE_PATH, load_csv
from data_processing.simulator import Simulation
from data_processing.validation import METADATA_NAMES, TIME_NAMES, normalized, validate_data
from data_processing.workspace import Workspace
from visualization.dashboard import load_dashboard_style
from visualization.dataset_view import show_dataset_recovery
from visualization.heatmap import show_heatmap
from visualization.laboratory import show_laboratory
from visualization.live_estimator import show_live_estimator
from visualization.monitoring import show_control_room
from visualization.simulator_view import show_simulator

PAGES = ("Control Room", "Dataset Recovery", "Live Simulator", "Live Manual Estimator",
         "Interpolation Laboratory", "Recovery Heatmap")


@st.cache_data(show_spinner=False, max_entries=5)
def sample_content() -> bytes:
    return SAMPLE_PATH.read_bytes()


@st.cache_data(show_spinner=False, max_entries=5)
def read_dataset(content: bytes):
    return load_csv(content)


@st.cache_data(show_spinner=False, max_entries=5)
def validate(content: bytes, timestamp: str, excluded: tuple[str, ...]):
    return validate_data(read_dataset(content), timestamp, excluded)


def go(page: str, sensor: str | None = None, *, start: bool = False) -> None:
    state = st.session_state
    state.page = page
    if sensor is not None:
        state.workspace.sensor = sensor
        if page == "Recovery Heatmap":
            state.heat_sensor = sensor
    if start and state.simulation.position < state.simulation.total:
        state.simulation.running = True
        state.simulation.next_tick = monotonic()


def load_workspace():
    with st.sidebar.expander("Active dataset", expanded=st.session_state.page == "Dataset Recovery"):
        source = st.radio("Dataset", ("Sample IIoT dataset", "Upload a CSV"), key="dataset_source")
        try:
            if source == "Upload a CSV":
                upload = st.file_uploader("Sensor CSV", type=["csv"])
                if upload is None:
                    return None, "Upload a CSV with a timestamp column and numerical sensor readings."
                content, filename = upload.getvalue(), upload.name
            else:
                content, filename = sample_content(), SAMPLE_PATH.name
            original = read_dataset(content)
            options = [name for name in original if normalized(name) not in METADATA_NAMES]
            if not options:
                raise ValueError("The CSV needs a timestamp column and at least one sensor column.")
            default = next((i for i, name in enumerate(options) if normalized(name) == "timestamp"),
                           next((i for i, name in enumerate(options) if normalized(name) in TIME_NAMES), None))
            dataset_id = sha256(content).hexdigest()
            timestamp = st.selectbox("Time column", options, index=default, key=f"time_{dataset_id}",
                                     placeholder="Choose a timestamp column")
            if timestamp is None:
                return None, "Choose the column that contains the measurement timestamps."
            excluded = ()
            if source == "Upload a CSV":
                candidates = [name for name in options if name != timestamp and normalized(name) not in TIME_NAMES]
                excluded = tuple(st.multiselect("Exclude IDs or other metadata", candidates, key=f"exclude_{dataset_id}_{timestamp}"))
            key = (dataset_id, timestamp, excluded)
            state = st.session_state
            workspace = state.get("workspace")
            if workspace is None or workspace.key != key:
                data = validate(content, timestamp, excluded)
                workspace = Workspace(key, original, data, data.readings.columns[0])
                workspace.log(f"Loaded {len(data.readings):,} rows and {len(data.readings.columns)} sensors.")
                missing = int(data.readings.isna().sum().sum())
                if missing:
                    workspace.log(f"Detected {missing:,} missing sensor readings.")
                state.workspace = workspace
                state.simulation = Simulation(data)
                state.pop("dataset_sensor", None)
                state.pop("heat_sensor", None)
            return (workspace, filename), None
        except FileNotFoundError:
            return None, f"Restore {SAMPLE_PATH.name} or upload a CSV."
        except (ValueError, OverflowError, OSError) as error:
            return None, f"Cannot use this dataset. {error}"


def main() -> None:
    st.set_page_config(page_title="SensorRecover · Sensor Data Recovery", layout="wide")
    load_dashboard_style()
    state = st.session_state
    state.setdefault("page", PAGES[0])
    with st.sidebar:
        st.html('<div class="recovery-controls"><span class="control-mark" aria-hidden="true">'
                '<i></i><i></i><i></i></span>SensorRecover</div>')
        st.caption("Industrial Sensor Monitoring & Numerical Data Recovery")
        page = st.radio("Workspace", PAGES, key="page", label_visibility="collapsed")
    if page != state.get("previous_page"):
        if page == "Interpolation Laboratory":
            state.pop("lab_base", None)
        state.previous_page = page

    selected, error = load_workspace()
    if "simulation" in state and (page != "Live Simulator" or not selected):
        state.simulation.running = False
    with st.sidebar:
        st.caption(f"● Dataset ready · {selected[1]}" if selected else "○ Awaiting dataset")
        st.caption("Methods · Linear and local Lagrange interpolation")

    workspace, filename = selected if selected else (None, "")
    if page == "Live Manual Estimator":
        show_live_estimator()
    elif page == "Interpolation Laboratory":
        show_laboratory(workspace)
    elif workspace is None:
        st.title("Industrial Control Room" if page == "Control Room" else page)
        st.info(error)
    elif page == "Control Room":
        show_control_room(workspace, go)
    elif page == "Dataset Recovery":
        show_dataset_recovery(workspace, filename, go)
    elif page == "Live Simulator":
        show_simulator(state.simulation)
    elif page == "Recovery Heatmap":
        show_heatmap(workspace, state.simulation)


if __name__ == "__main__":
    main()
