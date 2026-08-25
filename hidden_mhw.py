"""
Subsurface marine heatwaves that are invisible at the surface.

Hobday-style detection (climatology + seasonally-varying 90th percentile,
5-day minimum duration, 2-day gap joining) applied independently to:
    - satellite SST
    - mooring temperature at every depth
    - OHC 0-180 m

Then isolate days where the subsurface is in a MHW state but the surface is not.

NOTE ON BASELINE LENGTH: Hobday et al. (2016) specify a 30-year climatology.
This record is 5.75 years. The thresholds below are therefore a *relative*
baseline for this period, not a climatological one, and event counts should
not be compared against published MHW statistics. See caveats at the bottom.
"""
import os.path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ----------------------------------------------------------------------
# Hobday-style climatology and threshold
# ----------------------------------------------------------------------
def hobday_climatology(s, pctile=90, window=11, smooth=31):
    """
    Seasonally-varying mean and threshold for a daily series.

    window : half-width in days of the day-of-year pooling window
    smooth : final rolling-mean smoothing applied to both curves
    """
    doy = s.index.dayofyear.values
    doy = np.where(doy > 365, 365, doy)          # fold leap day

    clim = np.zeros(366)
    thr = np.zeros(366)
    for d in range(1, 366):
        # circular window around this day-of-year
        off = np.abs(doy - d)
        off = np.minimum(off, 365 - off)
        sel = s.values[off <= window // 2]
        clim[d] = np.nanmean(sel)
        thr[d] = np.nanpercentile(sel, pctile)

    def circ_smooth(x):
        w = np.r_[x[1:366], x[1:366], x[1:366]]
        w = pd.Series(w).rolling(smooth, center=True, min_periods=1).mean().values
        out = np.zeros(366)
        out[1:366] = w[365:730]
        return out

    clim, thr = circ_smooth(clim), circ_smooth(thr)
    return pd.Series(clim[doy], index=s.index), pd.Series(thr[doy], index=s.index)


def detect_mhw(s, min_duration=5, max_gap=2, pctile=90):
    """
    Return a boolean Series (in MHW state) plus the climatology and threshold.
    """
    clim, thr = hobday_climatology(s, pctile=pctile)
    exceed = (s > thr).values.copy()

    # join short gaps
    i = 0
    while i < len(exceed):
        if not exceed[i]:
            j = i
            while j < len(exceed) and not exceed[j]:
                j += 1
            gap = j - i
            if 0 < gap <= max_gap and i > 0 and j < len(exceed):
                exceed[i:j] = True
            i = j
        else:
            i += 1

    # drop short events
    state = np.zeros(len(exceed), bool)
    i = 0
    while i < len(exceed):
        if exceed[i]:
            j = i
            while j < len(exceed) and exceed[j]:
                j += 1
            if j - i >= min_duration:
                state[i:j] = True
            i = j
        else:
            i += 1

    return pd.Series(state, index=s.index), clim, thr


def event_table(state, s, clim, label=""):
    """Summarise contiguous True runs as an event table."""
    rows, i, v = [], 0, state.values
    while i < len(v):
        if v[i]:
            j = i
            while j < len(v) and v[j]:
                j += 1
            seg = slice(i, j)
            anom = (s - clim).iloc[seg]
            rows.append(dict(
                variable=label,
                start=s.index[i].date(), end=s.index[j-1].date(),
                duration=j-i,
                mean_intensity=anom.mean(),
                max_intensity=anom.max(),
                cumulative=anom.sum(),
            ))
            i = j
        else:
            i += 1
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Main analysis
# ----------------------------------------------------------------------
def subsurface_only_mhw(ds, surface_var="sst", deep_range=(60, 180)):
    sst = ds.sst.values
    if np.nanmean(sst) > 100:
        sst = sst - 273.15
    T = ds.temperature.to_pandas()
    sst = pd.Series(sst, index=T.index)
    ohc = pd.Series(ds.OHC_180m.values / 1e9, index=T.index)

    # --- detect at the surface -----------------------------------------
    sst_state, sst_clim, sst_thr = detect_mhw(sst)

    # --- detect at every depth -----------------------------------------
    depth_state = {}
    depth_anom = {}
    for d in T.columns:
        st, cl, th = detect_mhw(T[d])
        depth_state[d] = st
        depth_anom[d] = T[d] - cl
    depth_state = pd.DataFrame(depth_state)
    depth_anom = pd.DataFrame(depth_anom)

    # --- detect on OHC --------------------------------------------------
    ohc_state, ohc_clim, ohc_thr = detect_mhw(ohc)

    # --- the key mask: deep MHW while the surface is quiet -------------
    lo, hi = deep_range
    deep_cols = [d for d in T.columns if lo <= d <= hi]
    deep_frac = depth_state[deep_cols].mean(axis=1)     # fraction of deep levels in MHW
    hidden = (deep_frac >= 0.5) & (~sst_state)

    print(f"record length      : {len(T)} days "
          f"({T.index[0].date()} to {T.index[-1].date()})")
    print(f"surface MHW days   : {sst_state.sum():4d} "
          f"({100*sst_state.mean():.1f}%)")
    print(f"OHC MHW days       : {ohc_state.sum():4d} "
          f"({100*ohc_state.mean():.1f}%)")
    print(f"deep MHW days      : {(deep_frac>=0.5).sum():4d} "
          f"({100*(deep_frac>=0.5).mean():.1f}%)   [{lo}-{hi} m]")
    print(f"HIDDEN (deep, no surface signal): {hidden.sum():4d} "
          f"({100*hidden.mean():.1f}%)")
    both = (deep_frac >= 0.5) & sst_state
    print(f"deep AND surface   : {both.sum():4d}")
    print(f"-> {100*hidden.sum()/max((deep_frac>=0.5).sum(),1):.0f}% of deep MHW days "
          f"would be MISSED by an SST-only product")

    print("\n=== hidden subsurface events (>=5 days) ===")
    ht = event_table(hidden.astype(bool), depth_anom[deep_cols].mean(axis=1),
                     pd.Series(0.0, index=T.index), label="hidden")
    ht = ht[ht.duration >= 5]
    print(ht.round(2).to_string(index=False) if len(ht) else "  none")

    # --- fraction of MHW days by depth ---------------------------------
    print("\n=== MHW days per depth, split by whether SST also flagged ===")
    summ = pd.DataFrame({
        "mhw_days": depth_state.sum(),
        "with_sst_mhw": (depth_state & sst_state.values[:, None]).sum(),
    })
    summ["hidden_days"] = summ.mhw_days - summ.with_sst_mhw
    summ["pct_hidden"] = 100 * summ.hidden_days / summ.mhw_days.replace(0, np.nan)
    print(summ.round(1).to_string())

    return dict(sst=sst, sst_state=sst_state, sst_clim=sst_clim, sst_thr=sst_thr,
                depth_state=depth_state, depth_anom=depth_anom,
                ohc=ohc, ohc_state=ohc_state, ohc_clim=ohc_clim,
                hidden=hidden, deep_frac=deep_frac, events=ht, summary=summ,
                T=T, ssh=pd.Series(ds.ssh.values, index=T.index))


def plot_hidden(res, ds):
    T = res["T"]
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.6, 1, 0.9]})

    # 1. SST with threshold
    ax = axes[0]
    ax.plot(T.index, res["sst"], color="0.4", lw=0.7)
    ax.plot(T.index, res["sst_clim"], color="k", lw=1)
    ax.plot(T.index, res["sst_thr"], color="crimson", lw=1, ls="--")
    ax.fill_between(T.index, res["sst_clim"], res["sst"],
                    where=res["sst_state"], color="crimson", alpha=0.5)
    ax.set_ylabel("SST (\u00b0C)")
    ax.set_title("Surface MHW detection (red = SST above seasonal 90th percentile)")

    # 2. depth-resolved MHW state
    ax = axes[1]
    m = ax.pcolormesh(T.index, T.columns, res["depth_anom"].T,
                      cmap="RdBu_r", vmin=-3, vmax=3)
    ax.contour(T.index, T.columns, res["depth_state"].T.astype(float),
               levels=[0.5], colors="k", linewidths=0.8)
    ax.invert_yaxis()
    ax.set_ylabel("Depth (m)")
    ax.set_title("Temperature anomaly; black contour = MHW state at that depth")
    plt.colorbar(m, ax=ax, pad=0.01, label="\u00b0C")

    # 3. hidden-event mask
    ax = axes[2]
    ax.fill_between(T.index, 0, res["deep_frac"], color="steelblue", alpha=0.4,
                    label="fraction of 60-180 m levels in MHW")
    ax.fill_between(T.index, 0, 1, where=res["hidden"], color="darkorange",
                    alpha=0.55, label="HIDDEN: deep MHW, surface quiet")
    ax.fill_between(T.index, 0, 1, where=res["sst_state"], color="crimson",
                    alpha=0.25, label="surface MHW")
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction")
    ax.legend(fontsize=8, loc="upper left", ncol=3)

    # 4. SSH -- the predictor that would have caught them
    ax = axes[3]
    ssh = res["ssh"]
    ax.plot(T.index, ssh, color="navy", lw=0.7)
    ax.fill_between(T.index, ssh.min(), ssh.max(), where=res["hidden"],
                    color="darkorange", alpha=0.3)
    ax.set_ylabel("SSH (m)")
    ax.set_xlabel("")
    ax.set_title("SSH during hidden events \u2014 does altimetry see what SST misses?")

    for a in axes:
        a.grid(alpha=0.25)
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    data_path = "/home/maira/GitHub/DataOceanHeat"
    ds = xr.open_dataset(os.path.join(data_path,"NWSBAR.nc" ))
    res = subsurface_only_mhw(ds)
    plot_hidden(res, ds)
    plt.savefig("hidden_subsurface_mhw.png", dpi=140, bbox_inches="tight")

    # does SSH discriminate hidden events?
    h = res["hidden"]
    ssh = res["ssh"]
    print(f"\nmean SSH during hidden events : {ssh[h].mean():+.4f} m")
    print(f"mean SSH otherwise            : {ssh[~h].mean():+.4f} m")
    print(f"mean SSH during surface MHW   : {ssh[res['sst_state']].mean():+.4f} m")
