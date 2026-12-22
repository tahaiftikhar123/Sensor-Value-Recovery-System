"""Shared dashboard branding and CSV export."""

from io import StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

STYLE = Path(__file__).with_name("dashboard.css")
MARK = '<span class="control-mark" aria-hidden="true"><i></i><i></i><i></i></span>'
TABLE_ROW_HEIGHT = 38


def load_dashboard_style() -> None:
    st.html(f"<style>{STYLE.read_text(encoding='utf-8')}</style>")


def show_workspace_header() -> None:
    st.html(
        f'<div class="workspace-brand" role="banner">{MARK}'
        '<span role="heading" aria-level="1">Sensor Recovery System</span></div>'
    )


def show_sidebar_brand() -> None:
    st.html(f'<div class="sidebar-brand">{MARK}<span>SensorRecover</span></div>')


def show_table(data: pd.DataFrame, *, column_config=None, **kwargs) -> None:
    """Align readings with the left edge of each Streamlit column heading."""
    columns = {name: st.column_config.Column(alignment="left") for name in data.columns}
    columns.update(column_config or {})
    st.dataframe(data, hide_index=True, row_height=TABLE_ROW_HEIGHT, column_config=columns, **kwargs)


def download_csv(label: str, table: pd.DataFrame, filename: str) -> None:
    output = StringIO(newline="")
    table.to_csv(output, index=False)
    st.download_button(label, output.getvalue().encode("utf-8-sig"), filename, "text/csv", on_click="ignore")
