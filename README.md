# Brownian Motion

Tracking 1 micron silica spheres under a microscope to measure the
diffusion coefficient and estimate Boltzmann's constant.

A bead suspended in water gets knocked around by thermal collisions with
water molecules. Over time its mean squared displacement grows linearly,
and the slope gives the diffusion coefficient D. Feeding D into the
Stokes-Einstein relation, together with the bead size, temperature, and
water viscosity, gives a value for Boltzmann's constant k_B.

## What the code does

`brownian_motion.py` runs the full analysis:

1. Load the video and convert frames to grayscale.
2. Cut out a clip window (the part of the video where the sample is in
   focus and reasonably still).
3. Detect beads with `trackpy`, then filter out clumps, blobs that are
   too bright or too dim, and anything near the edge or a known bad spot.
4. Link detections across frames into trajectories and drop short ones.
5. Measure and subtract the bulk drift (slow flow across the field of
   view).
6. Compute the mean squared displacement, fit its slope, and get
   D = slope / 4 for 2D motion.
7. Back out k_B from Stokes-Einstein and compare to the accepted value.
8. Compare the drift to the size of a single Brownian step, as a check
   that the tracking is picking up real thermal motion and not flow.

The file is split into `# %%` cells so you can run it straight through
or step through it in VS Code or a Jupyter window and check each plot
before moving on.

`extract_frame.py` is a small helper that saves one frame of a video as
a PNG, which is useful for checking focus or grabbing a calibration
frame:

```
python extract_frame.py my_video.avi --time 270 --out calibration_frame.png
```

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11 on macOS. `trackpy` and `PIMS` also pull in
`PyAV` for reading video.

## Running it

The video files are large (hundreds of MB to a few GB) so they are not
in the repo. Record your own brightfield clip of beads in water, or use
any similar particle-tracking video, then:

1. Set `VIDEO_PATH` near the top of `brownian_motion.py`.
2. Set `SCALE` (microns per pixel) for your camera and objective. The
   value in the file is for a Thorlabs DCC1240M on a 40x objective;
   `extract_frame.py` plus a stage micrometer is one way to measure it.
3. Adjust `START_SEC` / `END_SEC` to a stretch of video where the beads
   are in focus and drift is small.
4. Run the file and check each plot. The detection parameters
   (`DIAMETER`, `MINMASS`, `MAXMASS`, `MAX_ECC`) usually need a little
   tuning per video; the mass and eccentricity histograms in Step 4 show
   where to put the cutoffs.

Results are printed to the console: the fitted D, the implied k_B, and
the percent error against the accepted value.

## Notes and assumptions

- Temperature and viscosity are assumed, not measured. The script uses
  22 C and the corresponding water viscosity. An error in temperature
  feeds almost linearly into k_B.
- The MSD fit uses only the 10th to 35th percentile of lag times. Short
  lags are dominated by localization noise and long lags have too few
  independent samples.
- `processes=1` is set for `trackpy.batch` because multiprocessing
  re-imports the script on macOS.
- The `filter_for_plot` helper only cleans up the trajectory plots. It
  does not change the data that goes into the MSD.
