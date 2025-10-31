import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Config: change these to alter behavior/style easily
CSV_PATH = "simulation_cleaned.csv"
OUT_DIR = "images"
MIN_MARKER_SIZE = 20
MAX_MARKER_SIZE = 300
CMAP = "viridis"
DEFAULT_COLOR = "C0"
ALPHA = 0.75
DPI = 200

def choose_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def make_metrics():
    M = []
    
    def operating_temp(df):
        col = choose_column(df, ["operating_temperature", "operating_temp", "temperature", "temp"])
        return df[col] if col is not None else None
    M.append({"label": "operating_temperature", "type": "color", "func": operating_temp})
    
    def auger_ratio(df):
        a, s = "outer_auger_outer", "system_length"
        if a in df.columns and s in df.columns:
            denom = df[s].replace(0, np.nan)
            return (df[a] / denom).replace([np.inf, -np.inf], np.nan)
        return None
    M.append({"label": "auger_ratio_outer_over_system_length", "type": "size", "func": auger_ratio})
    
    def fill_ratio(df):
        a, b = "fill_percentage_inner", "fill_percentage_outer"
        if a in df.columns and b in df.columns:
            denom = df[b].replace(0, np.nan)
            return (df[a] / denom).replace([np.inf, -np.inf], np.nan)
        return None
    M.append({"label": "fill_ratio_inner_over_outer", "type": "size", "func": fill_ratio})
    
    def pitch_ratio(df):
        a, b = "pitch_inner", "pitch_outer"
        if a in df.columns and b in df.columns:
            denom = df[b].replace(0, np.nan)
            return (df[a] / denom).replace([np.inf, -np.inf], np.nan)
        return None
    M.append({"label": "pitch_ratio_inner_over_outer", "type": "size", "func": pitch_ratio})
    
    def storage_time(df):
        col = choose_column(df, ["storage_time", "storage_time_hours", "storage_hours"])
        return df[col] if col is not None else None
    M.append({"label": "storage_time", "type": "color", "func": storage_time})
    
    def energy_density(df):
        col = choose_column(df, ["energy_density", "energy_density_kwh_per_m3"])
        return df[col] if col is not None else None
    M.append({"label": "energy_density", "type": "size", "func": energy_density})
    
    # color: RTE thermal
    def rte_thermal(df):
        col = choose_column(df, ["round_trip_efficiency_thermal", "rte_thermal", "efficiency_thermal"])
        return df[col] if col is not None else None
    M.append({"label": "rte_thermal", "type": "color", "func": rte_thermal})
    
    # color: RTE carnot
    def rte_carnot(df):
        col = choose_column(df, ["round_trip_efficiency_carnot", "rte_carnot", "efficiency_carnot"])
        return df[col] if col is not None else None
    M.append({"label": "rte_carnot", "type": "color", "func": rte_carnot})
    
    return M

METRICS = make_metrics()

def scale_sizes(series, min_size=MIN_MARKER_SIZE, max_size=MAX_MARKER_SIZE):
    s = pd.Series(series).astype(float)
    s = s.replace([np.inf, -np.inf], np.nan)
    valid = s.dropna()
    if valid.empty:
        return np.full(len(s), (min_size + max_size) / 2.0)
    vmin = valid.min()
    vmax = valid.max()
    if pd.isna(vmin) or pd.isna(vmax) or vmin == vmax:
        return np.full(len(s), (min_size + max_size) / 2.0)
    norm = (s - vmin) / (vmax - vmin)
    norm = norm.clip(0, 1).fillna(0.5)
    sizes = min_size + norm * (max_size - min_size)
    return sizes.values

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(CSV_PATH)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("Numeric columns found:", numeric_cols)
if len(numeric_cols) < 2:
    raise RuntimeError("Not enough numeric columns")

numeric_cols = list(numeric_cols)

metric_series_cache = {}
for m in METRICS:
    try:
        series = m["func"](df)
    except Exception:
        series = None
    if isinstance(series, pd.Series):
        metric_series_cache[m["label"]] = series
    else:
        metric_series_cache[m["label"]] = None

pairs = list(itertools.combinations(numeric_cols, 2))
print(f"Preparing to create {len(pairs)} pairwise plots.")
created_count = 0

for x, y in pairs:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df[x], df[y], s=(MIN_MARKER_SIZE + MAX_MARKER_SIZE)/2.0, color=DEFAULT_COLOR, alpha=ALPHA)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs {x}")
    plt.tight_layout()
    base_fname = f"{y}_vs_{x}.png"
    base_path = os.path.join(OUT_DIR, base_fname)
    fig.savefig(base_path, dpi=DPI)
    plt.close(fig)
    created_count += 1

    for m in METRICS:
        label = m["label"]
        mtype = m["type"]
        series = metric_series_cache.get(label)
        if series is None:
            continue
        if label in (x, y):
            continue

        fig, ax = plt.subplots(figsize=(6, 5))
        xv = df[x].values
        yv = df[y].values

        if mtype == "color":
            c_series = pd.to_numeric(series, errors="coerce")
            c = c_series.values.astype(float)
            cmasked = np.ma.masked_invalid(c)
            if cmasked.mask.all():
                sc = ax.scatter(xv, yv, s=(MIN_MARKER_SIZE + MAX_MARKER_SIZE)/2.0, color=DEFAULT_COLOR, alpha=ALPHA, edgecolor="none")
            else:
                vmin = np.nanmin(c)
                vmax = np.nanmax(c)
                if np.isclose(vmin, vmax, equal_nan=False):
                    vmin = vmin - 0.5 if np.isfinite(vmin) else 0.0
                    vmax = vmax + 0.5 if np.isfinite(vmax) else 1.0
                norm = plt.Normalize(vmin=vmin, vmax=vmax)
                sc = ax.scatter(xv, yv, c=cmasked, cmap=CMAP, norm=norm, s=(MIN_MARKER_SIZE + MAX_MARKER_SIZE)/2.0, alpha=ALPHA, edgecolor="none")
                cbar = fig.colorbar(sc, ax=ax)
                cbar.set_label(label)
        elif mtype == "size":
            svals = pd.to_numeric(series, errors="coerce").values.astype(float)
            sizes = scale_sizes(pd.Series(svals))
            sc = ax.scatter(xv, yv, s=sizes, color=DEFAULT_COLOR, alpha=ALPHA, edgecolor="none")
            try:
                quantiles = np.nanpercentile(svals, [10, 50, 90])
                if not np.all(np.isnan(quantiles)):
                    handles = []
                    labels = []
                    for q in quantiles:
                        if np.isnan(q):
                            continue
                        qsize = scale_sizes(pd.Series([q]))[0]
                        handles.append(plt.Line2D([], [], marker="o", linestyle="", color=DEFAULT_COLOR, markersize=np.sqrt(qsize)))
                        labels.append(f"{label}={q:.3g}")
                    if handles:
                        ax.legend(handles, labels, title=label, scatterpoints=1, frameon=True)
            except Exception:
                pass
        else:
            ax.scatter(xv, yv, s=(MIN_MARKER_SIZE + MAX_MARKER_SIZE)/2.0, color=DEFAULT_COLOR, alpha=ALPHA, edgecolor="none")

        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(f"{y} vs {x}  ({label})")
        plt.tight_layout()
        fname = f"{y}_vs_{x}__{label}.png"
        fpath = os.path.join(OUT_DIR, fname)
        fig.savefig(fpath, dpi=DPI)
        plt.close(fig)
        created_count += 1

print(f"Done. Created {created_count} images in folder: {OUT_DIR}")
