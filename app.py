from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


DEFAULT_DATA_PATH = "state-population-estimations.tsv"

STATE_ABBR: Dict[str, str] = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI",
    "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ",
    "New Mexico": "NM", "New York": "NY", "North Carolina": "NC", "North Dakota": "ND",
    "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

REGION_MAP: Dict[str, str] = {
    # Northeast
    "Connecticut": "Northeast", "Maine": "Northeast", "Massachusetts": "Northeast",
    "New Hampshire": "Northeast", "Rhode Island": "Northeast", "Vermont": "Northeast",
    "New Jersey": "Northeast", "New York": "Northeast", "Pennsylvania": "Northeast",
    # Midwest
    "Illinois": "Midwest", "Indiana": "Midwest", "Michigan": "Midwest", "Ohio": "Midwest",
    "Wisconsin": "Midwest", "Iowa": "Midwest", "Kansas": "Midwest", "Minnesota": "Midwest",
    "Missouri": "Midwest", "Nebraska": "Midwest", "North Dakota": "Midwest", "South Dakota": "Midwest",
    # South
    "Delaware": "South", "Florida": "South", "Georgia": "South", "Maryland": "South",
    "North Carolina": "South", "South Carolina": "South", "Virginia": "South",
    "District of Columbia": "South", "West Virginia": "South", "Alabama": "South",
    "Kentucky": "South", "Mississippi": "South", "Tennessee": "South", "Arkansas": "South",
    "Louisiana": "South", "Oklahoma": "South", "Texas": "South",
    # West
    "Arizona": "West", "Colorado": "West", "Idaho": "West", "Montana": "West", "Nevada": "West",
    "New Mexico": "West", "Utah": "West", "Wyoming": "West", "Alaska": "West",
    "California": "West", "Hawaii": "West", "Oregon": "West", "Washington": "West",
}

DIVISION_MAP: Dict[str, str] = {
    # 1 New England
    "Connecticut": "New England", "Maine": "New England", "Massachusetts": "New England",
    "New Hampshire": "New England", "Rhode Island": "New England", "Vermont": "New England",
    # 2 Middle Atlantic
    "New Jersey": "Middle Atlantic", "New York": "Middle Atlantic", "Pennsylvania": "Middle Atlantic",
    # 3 East North Central
    "Illinois": "East North Central", "Indiana": "East North Central", "Michigan": "East North Central",
    "Ohio": "East North Central", "Wisconsin": "East North Central",
    # 4 West North Central
    "Iowa": "West North Central", "Kansas": "West North Central", "Minnesota": "West North Central",
    "Missouri": "West North Central", "Nebraska": "West North Central", "North Dakota": "West North Central",
    "South Dakota": "West North Central",
    # 5 South Atlantic
    "Delaware": "South Atlantic", "Florida": "South Atlantic", "Georgia": "South Atlantic",
    "Maryland": "South Atlantic", "North Carolina": "South Atlantic", "South Carolina": "South Atlantic",
    "Virginia": "South Atlantic", "District of Columbia": "South Atlantic", "West Virginia": "South Atlantic",
    # 6 East South Central
    "Alabama": "East South Central", "Kentucky": "East South Central",
    "Mississippi": "East South Central", "Tennessee": "East South Central",
    # 7 West South Central
    "Arkansas": "West South Central", "Louisiana": "West South Central",
    "Oklahoma": "West South Central", "Texas": "West South Central",
    # 8 Mountain
    "Arizona": "Mountain", "Colorado": "Mountain", "Idaho": "Mountain", "Montana": "Mountain",
    "Nevada": "Mountain", "New Mexico": "Mountain", "Utah": "Mountain", "Wyoming": "Mountain",
    # 9 Pacific
    "Alaska": "Pacific", "California": "Pacific", "Hawaii": "Pacific", "Oregon": "Pacific", "Washington": "Pacific",
}

@st.cache_data(show_spinner=False)
def load_raw_df(file_like: io.BytesIO | str) -> pd.DataFrame:
    return pd.read_csv(file_like, sep="\t", dtype=str)

def detect_year_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.isdigit()]

def clean_and_long(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, List[int]]:
    years_str = detect_year_columns(df_raw)
    df = df_raw.copy()
    for y in years_str:
        df[y] = (
            df[y].str.replace(",", "", regex=False).str.strip().replace({"": np.nan}).astype("Int64")
        )

    df["Abbr"] = df["State"].map(STATE_ABBR)
    df["Region"] = df["State"].map(REGION_MAP)
    df["Division"] = df["State"].map(DIVISION_MAP)

    tidy = df.melt(
        id_vars=["State", "Abbr", "Region", "Division"],
        value_vars=years_str,
        var_name="Year",
        value_name="Population",
    )
    tidy["Year"] = tidy["Year"].astype(int)
    tidy = tidy.dropna(subset=["Population"]).reset_index(drop=True)

    baseline = tidy[tidy["Year"] == tidy["Year"].min()].set_index("State")["Population"].rename("Baseline2010")
    tidy = tidy.join(baseline, on="State")
    tidy["AbsChange"] = tidy["Population"] - tidy["Baseline2010"]
    tidy["PctChange"] = np.where(
        tidy["Baseline2010"].astype(float) == 0,
        np.nan,
        (tidy["Population"] - tidy["Baseline2010"]) / tidy["Baseline2010"].astype(float),
    )

    years = sorted(tidy["Year"].unique().tolist())
    return tidy, years

def format_number(n: float | int | pd.Series, decimals: int = 0) -> str:
    return f"{float(n):,.{decimals}f}" if pd.notnull(n) else "—"


st.set_page_config(page_title="US Population Dashboard", layout="wide", page_icon="🗺️")
st.title("🗺️ US Population Dashboard (2010–2019)")
st.caption("Interactive choropleth with **Census Region/Division** filters, metrics, and year animation.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload TSV (State + 2010–2019)", type=["tsv"])
    use_default = st.toggle("Use default sample path", value=True)

    try:
        if uploaded is not None:
            raw_df = load_raw_df(uploaded)
        elif use_default:
            raw_df = load_raw_df(DEFAULT_DATA_PATH)
        else:
            st.info("Upload a TSV or enable the default sample path.")
            st.stop()
    except Exception as e:  
        st.error(f"Failed to read TSV: {e}")
        st.stop()

    tidy, years = clean_and_long(raw_df)
    available_states = sorted(tidy.loc[tidy["Abbr"].notna(), "State"].unique().tolist())
    region_list = ["Northeast", "Midwest", "South", "West"]
    division_list = sorted(set(DIVISION_MAP.values()))

    st.header("Filters")
    mode = st.selectbox("Filter mode", ["All US", "By Region", "By Division", "Custom States"])

    selected_regions: List[str] = []
    selected_divisions: List[str] = []
    selected_states: List[str] = []

    if mode == "By Region":
        selected_regions = st.multiselect("Census Regions", region_list, default=region_list[:1])
    elif mode == "By Division":
        selected_divisions = st.multiselect("Census Divisions", division_list, default=[division_list[0]])
    elif mode == "Custom States":
        selected_states = st.multiselect("States", available_states, default=["California", "Texas", "Florida"])

    year = st.slider("Year", min_value=years[0], max_value=years[-1], value=years[-1], step=1)

    metric = st.radio(
        "Metric",
        ["Population", "Change since 2010", "% Change since 2010"],
        help="Value rendered on the map.",
    )

    animate = st.checkbox("Animate 2010→2019", value=True)
    show_table = st.checkbox("Show data table", value=True)
    show_labels = st.checkbox("Show state labels on hover", value=True)



if mode == "All US":
    keep_mask_all_years = tidy["Abbr"].notna()
elif mode == "By Region":
    keep_mask_all_years = tidy["Region"].isin(selected_regions) & tidy["Abbr"].notna()
elif mode == "By Division":
    keep_mask_all_years = tidy["Division"].isin(selected_divisions) & tidy["Abbr"].notna()
else:
    keep_mask_all_years = tidy["State"].isin(selected_states) & tidy["Abbr"].notna()

metric_col = {
    "Population": "Population",
    "Change since 2010": "AbsChange",
    "% Change since 2010": "PctChange",
}[metric]

df_range = tidy[keep_mask_all_years]
if metric == "% Change since 2010":
    vmin = float(df_range["PctChange"].min()) if not df_range.empty else 0.0
    vmax = float(df_range["PctChange"].max()) if not df_range.empty else 0.0
else:
    vmin = float(df_range[metric_col].min()) if not df_range.empty else 0.0
    vmax = float(df_range[metric_col].max()) if not df_range.empty else 0.0
if vmin == vmax:
    vmin, vmax = (0.0, vmax or 1.0)


df_year = tidy[(tidy["Year"] == year) & keep_mask_all_years].copy()


left, mid, right = st.columns(3)
with left:
    st.metric("States shown", value=len(df_year))
with mid:
    total_pop = int(df_year["Population"].sum()) if not df_year.empty else 0
    st.metric(f"Total population ({year})", value=f"{total_pop:,}")
with right:
    avg_pop = float(df_year["Population"].mean()) if not df_year.empty else 0.0
    st.metric("Average per state", value=format_number(avg_pop))


st.subheader(f"US Map — {metric}{' (animated)' if animate else f' in {year}'}")

if animate:
    
    df_map_anim = tidy.copy()
    df_map_anim["MapValue"] = np.where(keep_mask_all_years, df_map_anim[metric_col], np.nan)

    fig = px.choropleth(
        df_map_anim,
        locations="Abbr",
        locationmode="USA-states",
        scope="usa",
        color="MapValue",
        animation_frame="Year",
        animation_group="Abbr",
        hover_name="State" if show_labels else None,
        hover_data={
            "Region": True,
            "Division": True,
            "Population": ":,",
            "AbsChange": ":,",
            "PctChange": ":.2%",  
            "Abbr": False,
            "MapValue": False,
        },
        labels={
            "MapValue": metric,
            "Population": "Population",
            "AbsChange": "Δ since 2010",
            "PctChange": "% since 2010",
        },
    )
   
    fig.update_layout(
        coloraxis=dict(cmin=vmin, cmax=vmax, colorbar=dict(title=metric, ticksuffix="%" if metric.startswith("%") else "")),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    fig.update_traces(marker_line_width=0.5, marker_line_color="white")

    
    try:
       
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 600
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 300
        fig.layout.updatemenus[0].buttons[0].label = "Play"
        fig.layout.updatemenus[0].buttons[1].label = "Pause"
    except Exception:
        pass

    st.plotly_chart(fig, use_container_width=True)

else:
    
    df_map = tidy[tidy["Year"] == year].copy()
    
    keep_mask_this_year = (df_map["Abbr"].notna()) & (
        True
        if mode == "All US"
        else (
            df_map["Region"].isin(selected_regions) if mode == "By Region"
            else df_map["Division"].isin(selected_divisions) if mode == "By Division"
            else df_map["State"].isin(selected_states)
        )
    )
    df_map["MapValue"] = np.where(keep_mask_this_year, df_map[metric_col], np.nan)

    fig = px.choropleth(
        df_map,
        locations="Abbr",
        locationmode="USA-states",
        scope="usa",
        color="MapValue",
        hover_name="State" if show_labels else None,
        hover_data={
            "Region": True,
            "Division": True,
            "Population": ":,",
            "AbsChange": ":,",
            "PctChange": ":.2%",
            "Abbr": False,
            "MapValue": False,
        },
        labels={
            "MapValue": metric,
            "Population": "Population",
            "AbsChange": "Δ since 2010",
            "PctChange": "% since 2010",
        },
    )
    fig.update_layout(
        coloraxis=dict(cmin=vmin, cmax=vmax, colorbar=dict(title=metric, ticksuffix="%" if metric.startswith("%") else "")),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    fig.update_traces(marker_line_width=0.5, marker_line_color="white")
    st.plotly_chart(fig, use_container_width=True)


if show_table:
    st.subheader("Filtered data")
    view_cols = ["State", "Region", "Division", "Year", "Population", "AbsChange", "PctChange", "Abbr"]
    table = tidy[keep_mask_all_years].copy()
    table = table[view_cols].sort_values(["Year", "Region", "State"]).reset_index(drop=True)
    table["PctChange"] = (table["PctChange"] * 100).round(2)
    st.dataframe(table, use_container_width=True, height=400)

    csv_buf = io.StringIO()
    table.to_csv(csv_buf, index=False)
    st.download_button(
        "Download CSV",
        data=csv_buf.getvalue(),
        file_name="population_filtered_2010_2019.csv",
        mime="text/csv",
    )

st.caption(
    "Notes: Puerto Rico/United States aggregates exist in the source but are excluded from the plotted locations (no 'USA-states' code for PR). "
    "Percent change is computed vs 2010 per state."
)
