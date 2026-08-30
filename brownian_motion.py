"""
Brownian motion analysis of 1 micron silica spheres in water.

Takes a brightfield microscopy video, tracks the beads with trackpy,
subtracts bulk drift, and pulls the diffusion coefficient D out of the
mean squared displacement. From D it back-computes Boltzmann's constant
via the Stokes-Einstein relation.

The file is written as a set of `# %%` cells so it can be run top to
bottom as a script or stepped through in an interactive window.
"""

# %%
import trackpy as tp
import pims
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # avoids a macOS backend crash when combined with PyAV
import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import linregress

# Plot style
COLOR_BLUE   = "#2a78d6"
COLOR_RED    = "#e34948"
COLOR_ORANGE = "#eb6834"
COLOR_GRAY   = "#898781"
CATEGORICAL_CYCLE = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
                     "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica", "Arial", "DejaVu Sans"],
    "figure.facecolor":  "#fcfcfb",
    "axes.facecolor":    "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor":    "#c3c2b7",
    "axes.labelcolor":   "#0b0b0b",
    "text.color":        "#0b0b0b",
    "xtick.color":       "#898781",
    "ytick.color":       "#898781",
    "axes.grid":         True,
    "grid.color":        "#e1e0d9",
    "grid.linewidth":    0.8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.prop_cycle":   plt.cycler(color=CATEGORICAL_CYCLE),
    "lines.linewidth":   2.0,
    "lines.markersize":  7,
    "legend.frameon":    False,
    "figure.dpi":        110,
    "savefig.dpi":       220,
})

# Calibration
# Thorlabs DCC1240M (5.3 um pixel pitch), 40x objective, no C-mount adapter.
SCALE     = 0.1325   # um/px = pixel pitch / magnification = 5.3 / 40
SPHERE_UM = 1.0      # bead diameter, um
SPHERE_PX = 19       # bead diameter in the video, px (odd, for trackpy)

MANUAL_FPS = None    # set this to override fps if the file's metadata is wrong

# %%
# Step 1: load the video

VIDEO_PATH = "tester_3.avi"

raw_frames = pims.open(VIDEO_PATH)

if MANUAL_FPS is not None:
    fps = MANUAL_FPS
    print(f"Using MANUAL_FPS override: {fps} fps")
else:
    try:
        fps = raw_frames.frame_rate
        print(f"fps read from file metadata: {fps}")
    except Exception:
        fps = 30.0
        print(f"Could not read fps from file, defaulting to {fps}")

total_frames = len(raw_frames)
duration_sec = total_frames / fps

print(f"Loaded {total_frames} frames, {fps:.2f} fps, {duration_sec:.1f} s total")
print(f"Frame size: {raw_frames.frame_shape[1]} x {raw_frames.frame_shape[0]} px")

# Indexed reader builds a one-time frame index for fast random access (~1-2 min).
print("Building frame index (one-time cost)...")
indexed_frames = pims.PyAVReaderIndexed(VIDEO_PATH)


@pims.pipeline
def to_gray(frame):
    return frame.mean(axis=2).astype(np.uint8)


frames = to_gray(indexed_frames)

# %%
# Step 2: pick a clip window

START_SEC = 270
END_SEC   = 330

start_frame = int(START_SEC * fps)
end_frame   = int(END_SEC * fps)
clip        = frames[start_frame:end_frame]

print(f"Clip: frames {start_frame}-{end_frame} "
      f"({len(clip)} frames, {END_SEC - START_SEC} s)")

# %%
# Step 3: preview a frame

PREVIEW_FRAME = 0

plt.figure(figsize=(10, 8))
plt.imshow(clip[PREVIEW_FRAME], cmap='gray')
plt.title(f"Preview: clip frame {PREVIEW_FRAME} "
          f"(video second {START_SEC + PREVIEW_FRAME / fps:.1f})")
plt.colorbar(label="Pixel intensity")
plt.show()

# %%
# Step 4: detect particles in a single frame

DIAMETER = 19     # expected particle size, px (odd)
MINMASS  = 1000   # minimum blob brightness, clears background noise
MAXMASS  = 5000   # maximum blob brightness, excludes clumps
MAX_ECC  = 0.5    # maximum eccentricity, excludes elongated/clumped blobs
INVERT   = False  # particles are bright on a dark background

MIN_SEPARATION = 30   # px; drop detections with a neighbour this close (overlapping rings)


def exclude_clumped(df, min_separation, frame_col=None):
    """Drop detections that have another detection within min_separation px."""
    groups = df.groupby(frame_col) if frame_col else [(None, df)]
    keep_idx = []
    for _, group in groups:
        if len(group) < 2:
            keep_idx.extend(group.index)
            continue
        dists = squareform(pdist(group[['x', 'y']].values))
        np.fill_diagonal(dists, np.inf)
        isolated = dists.min(axis=1) >= min_separation
        keep_idx.extend(group.index[isolated])
    return df.loc[keep_idx]


EXCLUDE_POINTS = []      # manual exclusion zones: [(x, y), ...]
EXCLUDE_RADIUS = 25      # px


def exclude_by_location(df, points, radius):
    """Drop detections within radius px of any point in points."""
    if not points:
        return df
    coords = df[['x', 'y']].values
    keep = np.ones(len(df), dtype=bool)
    for px, py in points:
        keep &= np.hypot(coords[:, 0] - px, coords[:, 1] - py) >= radius
    return df[keep]


EXCLUDE_X_MAX = 760   # drop detections past this x coordinate


def exclude_by_x_max(df, x_max):
    if x_max is None:
        return df
    return df[df['x'] <= x_max]


def filter_for_plot(df, rms_min=0.5, rms_max=4.0):
    """Display-only filter that drops stuck and noise-only trajectories.

    Used to keep the trajectory plots readable. It does not touch the
    data that feeds the MSD.
    """
    df = df.reset_index(drop=True)
    keep_ids = []
    for pid, g in df.groupby('particle'):
        g = g.sort_values('frame')
        dx = g['x'].diff().dropna()
        dy = g['y'].diff().dropna()
        if len(dx) == 0:
            continue
        rms = np.sqrt((dx ** 2 + dy ** 2).mean())
        if rms_min <= rms <= rms_max:
            keep_ids.append(pid)
    return df[df['particle'].isin(keep_ids)]


f_test_raw = tp.locate(clip[PREVIEW_FRAME], DIAMETER, minmass=MINMASS, invert=INVERT)

f_test_massecc  = f_test_raw[(f_test_raw['mass'] <= MAXMASS) & (f_test_raw['ecc'] <= MAX_ECC)]
f_test_isolated = exclude_clumped(f_test_massecc, MIN_SEPARATION)
f_test_located  = exclude_by_location(f_test_isolated, EXCLUDE_POINTS, EXCLUDE_RADIUS)
f_test          = exclude_by_x_max(f_test_located, EXCLUDE_X_MAX)

print(f"Detected {len(f_test_raw)} raw blobs in the test frame")
print(f"Kept {len(f_test)} as single spheres, "
      f"dropped {len(f_test_raw) - len(f_test)} likely clumps")
print(f_test[['x', 'y', 'mass', 'size', 'ecc']].head(10))

fig, ax = plt.subplots(figsize=(10, 8))
tp.annotate(f_test, clip[PREVIEW_FRAME], ax=ax, color=COLOR_BLUE,
            plot_style={'markersize': 12, 'markeredgewidth': 2, 'fillstyle': 'none'})
ax.set_title(f"Detected single spheres (n={len(f_test)})")
ax.grid(False)
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(f_test_raw['mass'], bins=30, color=COLOR_BLUE, edgecolor='#fcfcfb')
plt.xlabel("Mass (total brightness)")
plt.ylabel("Count")
plt.title("Particle mass distribution")
plt.axvline(MINMASS, color=COLOR_RED, linestyle='--', linewidth=2, label=f"MINMASS = {MINMASS}")
plt.axvline(MAXMASS, color=COLOR_ORANGE, linestyle='--', linewidth=2, label=f"MAXMASS = {MAXMASS}")
plt.legend()
plt.show()

plt.figure(figsize=(8, 5))
plt.hist(f_test_raw['ecc'], bins=30, color=COLOR_BLUE, edgecolor='#fcfcfb')
plt.xlabel("Eccentricity (0 = round, 1 = elongated)")
plt.ylabel("Count")
plt.title("Eccentricity distribution")
plt.axvline(MAX_ECC, color=COLOR_RED, linestyle='--', linewidth=2, label=f"MAX_ECC = {MAX_ECC}")
plt.legend()
plt.show()

# %%
# Step 4b: manual seeding (alternative to automatic detection)
# Click each sphere's center: left-click adds, right-click undoes, Enter finishes.

USE_MANUAL_SEEDING = False

if USE_MANUAL_SEEDING:
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(clip[PREVIEW_FRAME], cmap='gray')
    ax.set_title("Click the center of each single sphere, then press Enter")
    clicked_pts = plt.ginput(n=-1, timeout=0)
    plt.close(fig)

    SEED_POINTS = [(round(x), round(y)) for x, y in clicked_pts]
    print(f"Picked {len(SEED_POINTS)} seed points:")
    for i, (x, y) in enumerate(SEED_POINTS):
        print(f"  particle {i}: x={x}, y={y}")
else:
    print("USE_MANUAL_SEEDING is False, using automatic detection instead.")

# %%
# Step 5b: track manually-seeded spheres

MAX_STEP = 10   # max px a sphere can move frame to frame

if USE_MANUAL_SEEDING:
    print("Detecting candidate blobs in every frame...")
    tp.quiet()
    f_all_raw = tp.batch(clip, DIAMETER, minmass=MINMASS, invert=INVERT, processes=1)

    records = []
    for pid, (seed_x, seed_y) in enumerate(SEED_POINTS):
        cur_x, cur_y = seed_x, seed_y
        for frame_no, group in f_all_raw.groupby('frame'):
            dist = np.hypot(group['x'] - cur_x, group['y'] - cur_y)
            j = dist.idxmin()
            if dist[j] > MAX_STEP:
                continue
            cur_x, cur_y = group.loc[j, 'x'], group.loc[j, 'y']
            records.append({'frame': frame_no, 'x': cur_x, 'y': cur_y,
                            'mass': group.loc[j, 'mass'], 'particle': pid})

    traj_filtered = pd.DataFrame(records)
    print(f"Tracked {traj_filtered['particle'].nunique()} spheres, "
          f"{len(traj_filtered)} position records across {len(clip)} frames")

    plt.figure(figsize=(10, 8))
    tp.plot_traj(traj_filtered)
    plt.title("Manually-seeded single-sphere trajectories (raw)")
    plt.show()
else:
    print("USE_MANUAL_SEEDING is False, skipping.")

# %%
# Step 5: detect particles across all frames

if not USE_MANUAL_SEEDING:
    print("Processing all frames...")
    tp.quiet()
    # processes=1 avoids a multiprocessing re-import issue on macOS
    f_all_raw = tp.batch(clip, DIAMETER, minmass=MINMASS, invert=INVERT, processes=1)

    f_all_massecc  = f_all_raw[(f_all_raw['mass'] <= MAXMASS) & (f_all_raw['ecc'] <= MAX_ECC)]
    f_all_isolated = exclude_clumped(f_all_massecc, MIN_SEPARATION, frame_col='frame')
    f_all_located  = exclude_by_location(f_all_isolated, EXCLUDE_POINTS, EXCLUDE_RADIUS)
    f_all          = exclude_by_x_max(f_all_located, EXCLUDE_X_MAX)

    print(f"Found {len(f_all_raw)} raw detections, kept {len(f_all)} single-sphere "
          f"detections across {len(clip)} frames")
else:
    print("USE_MANUAL_SEEDING is True, skipping automatic batch detection.")

# %%
# Step 6: link detections into trajectories

if not USE_MANUAL_SEEDING:
    SEARCH_RANGE = 20   # max px a particle can move between frames
    MEMORY       = 3    # frames a particle can vanish and still be relinked

    traj = tp.link(f_all, search_range=SEARCH_RANGE, memory=MEMORY)
    print(f"Linked into {traj['particle'].nunique()} trajectories")

    MIN_FRAMES = 5   # minimum frames a trajectory must span
    traj_filtered = tp.filter_stubs(traj, MIN_FRAMES)
    print(f"After dropping short trajectories: "
          f"{traj_filtered['particle'].nunique()} particles remain")

    traj_filtered_for_plot = filter_for_plot(traj_filtered)
    if len(traj_filtered_for_plot) == 0:
        traj_filtered_for_plot = traj_filtered
    plt.figure(figsize=(10, 8))
    tp.plot_traj(traj_filtered_for_plot)
    plt.title("Particle trajectories (raw, includes flow/drift)")
    plt.show()
else:
    print("USE_MANUAL_SEEDING is True, traj_filtered already set in Step 5b.")

# %%
# Step 7: subtract drift (flow correction)

drift = tp.compute_drift(traj_filtered)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
drift['x'].plot(ax=axes[0], title="Drift in X (px/frame)", color=COLOR_BLUE)
drift['y'].plot(ax=axes[1], title="Drift in Y (px/frame)", color=COLOR_BLUE)
plt.tight_layout()
plt.show()

traj_corrected = tp.subtract_drift(traj_filtered.copy(), drift)

traj_corrected_for_plot = filter_for_plot(traj_corrected)
if len(traj_corrected_for_plot) == 0:
    traj_corrected_for_plot = traj_corrected

fig_corrected, ax_corrected = plt.subplots(figsize=(10, 8))
tp.plot_traj(traj_corrected_for_plot, ax=ax_corrected)
ax_corrected.set_title("Particle trajectories (after drift subtraction)")
plt.show()

# %%
# Step 8: mean squared displacement

traj_um = traj_corrected.copy()
traj_um['x'] = traj_um['x'] * SCALE
traj_um['y'] = traj_um['y'] * SCALE

msd = tp.imsd(traj_um, mpp=1.0, fps=fps)

plt.figure(figsize=(8, 6))
plt.loglog(msd.index, msd.mean(axis=1), 'o-', color=COLOR_BLUE)
plt.xlabel("Time lag (s)")
plt.ylabel("MSD (um^2)")
plt.title("Mean squared displacement vs time")
plt.show()

# %%
# Step 9: diffusion coefficient D from the MSD slope
# For 2D Brownian motion, MSD = 4*D*t, so D = slope / 4.

msd_mean = msd.mean(axis=1).dropna()
time_arr = msd_mean.index.values
msd_arr  = msd_mean.values

# Fit the 10th to 35th percentile of lag times: short lags are noisy,
# long lags have poor statistics.
n = len(time_arr)
fit_start = max(1, int(n * 0.10))
fit_end   = max(fit_start + 2, int(n * 0.35))
slope, intercept, r, p, se = linregress(time_arr[fit_start:fit_end],
                                        msd_arr[fit_start:fit_end])

D = slope / 4.0   # um^2/s
print("\nResults")
print(f"  MSD slope         : {slope:.4f} um^2/s  (R^2 = {r ** 2:.4f})")
print(f"  Diffusion coeff D : {D:.4f} um^2/s")
print(f"  Scale used        : {SCALE} um/px")

# Sanity check against the Stokes-Einstein prediction
D_theory = 1.380649e-23 * 295.15 / (6 * np.pi * 0.955e-3 * (SPHERE_UM / 2) * 1e-6) * 1e12
print(f"  Theoretical D (Stokes-Einstein, ~22 C water): {D_theory:.4f} um^2/s")
print(f"  Measured / theoretical: {D / D_theory * 100:.1f}%")

plt.figure(figsize=(8, 6))
plt.plot(time_arr, msd_arr, 'o', color=COLOR_BLUE, label='Ensemble MSD')
plt.plot(time_arr[fit_start:fit_end],
         slope * time_arr[fit_start:fit_end] + intercept,
         '--', color=COLOR_RED, linewidth=2, label=f"Linear fit (D = {D:.4f} um^2/s)")
plt.xlabel("Time lag (s)")
plt.ylabel("MSD (um^2)")
plt.title("MSD with linear fit")
plt.legend()
plt.show()

# %%
# Step 10: Boltzmann's constant from the Stokes-Einstein relation
# D = k_B*T / (6*pi*eta*r), so k_B = D * 6*pi*eta*r / T

T_CELSIUS = 22.0        # assumed room temperature
T_KELVIN  = T_CELSIUS + 273.15
ETA       = 0.955e-3    # Pa*s, water viscosity at 22 C

r_meters = (SPHERE_UM / 2) * 1e-6
D_SI     = D * 1e-12

k_B = D_SI * 6 * np.pi * ETA * r_meters / T_KELVIN
k_B_ACCEPTED = 1.380649e-23   # J/K

print("\nBoltzmann constant")
print(f"  Assumed T         : {T_CELSIUS:.1f} C ({T_KELVIN:.2f} K)")
print(f"  Assumed viscosity : {ETA:.4e} Pa*s")
print(f"  Sphere radius     : {r_meters:.4e} m")
print(f"  Diffusion coeff D : {D:.4f} um^2/s ({D_SI:.4e} m^2/s)")
print(f"  k_B (measured)    : {k_B:.4e} J/K")
print(f"  k_B (accepted)    : {k_B_ACCEPTED:.4e} J/K")
print(f"  Percent error     : {abs(k_B - k_B_ACCEPTED) / k_B_ACCEPTED * 100:.1f}%")

# %%
# Step 11: drift vs Brownian step size

# drift is cumulative (Step 7); diff() recovers the per-frame shift that was subtracted
drift_step = drift.diff().dropna()
drift_per_frame_px = np.hypot(drift_step['x'].mean(), drift_step['y'].mean())
drift_per_frame_um = drift_per_frame_px * SCALE
drift_per_sec_um   = drift_per_frame_um * fps

brownian_step_um = np.sqrt(msd_mean.iloc[0])   # sqrt(<R^2>) at one frame lag (1/fps s)

print("\nDrift vs Brownian step")
print(f"  Mean drift per frame : {drift_per_frame_px:.4f} px = "
      f"{drift_per_frame_um:.4f} um ({drift_per_sec_um:.4f} um/s)")
print(f"  Brownian step (dt = {1 / fps:.4f} s): {brownian_step_um:.4f} um")
print(f"  Ratio (drift / Brownian step): {drift_per_frame_um / brownian_step_um:.3f}")
