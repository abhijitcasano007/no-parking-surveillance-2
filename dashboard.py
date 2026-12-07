"""Violation dashboard.   Run:  streamlit run dashboard.py"""
from __future__ import annotations

import os
import sqlite3
import time
from datetime import date

import pandas as pd
import streamlit as st

st.set_page_config(page_title="No-Parking Violations", layout="wide")
st.title("No-parking violations")

db_path = st.sidebar.text_input("Database", "violations.db")
search = st.sidebar.text_input("Search plate").strip().upper().replace(" ", "")
auto = st.sidebar.checkbox("Auto refresh every 10 s")

if not os.path.exists(db_path):
    st.info("No violations yet. Run `python main.py` first.")
    st.stop()

with sqlite3.connect(db_path) as conn:
    df = pd.read_sql("SELECT * FROM violations ORDER BY id DESC", conn)

if search:
    df = df[df["plate"].fillna("").str.contains(search)]

today = df[df["flagged_at"].str.startswith(date.today().isoformat())] if len(df) else df
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total violations", len(df))
c2.metric("Today", len(today))
c3.metric("Unique plates", df["plate"].dropna().nunique())
c4.metric("Plate not read", int(df["plate"].isna().sum()))

st.subheader("Log")
cols = [c for c in ["id", "flagged_at", "vehicle", "plate", "person", "person_source", "location",
                    "dwell_s", "alert_sent"] if c in df.columns]
st.dataframe(df[cols], use_container_width=True, hide_index=True)
st.download_button("Download CSV", df.to_csv(index=False), "violations.csv", "text/csv")

st.subheader("Latest evidence")
grid = st.columns(3)
for i, row in enumerate(df.head(12).itertuples()):
    with grid[i % 3]:
        if row.frame_path and os.path.exists(row.frame_path):
            st.image(row.frame_path, use_container_width=True)
        who = getattr(row, "person", None)
        st.caption(f"#{row.id} - {row.vehicle} - {row.plate or 'plate not read'}"
                   f"{' - ' + who if who else ''} - {row.flagged_at}")

if auto:
    time.sleep(10)
    st.rerun()
