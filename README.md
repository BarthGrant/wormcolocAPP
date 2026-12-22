# wormcolocAPP

Version 1.1.0

Measures **colocalization of two fluorescent markers** in *C. elegans* tissues
(intestine, coelomocytes, hypodermis, ALM neurons, ...) from spinning-disk z-stacks
acquired in MetaMorph (and other formats, below). Each channel is **deconvolved in 3D
with its own PSF**, the tissue is **outlined by hand** (or from an automatic outline
that you check), and colocalization is measured inside the outline:

* **Pearson's r** and **Spearman's rank correlation** of the two channels;
* **Manders' tM1 and tM2** with **Costes' automatic thresholds** on the same
  regression line as FIJI's Coloc 2 (which the lab's existing protocols use), and
  Pearson's r above those thresholds;
* the **Costes randomization test** (block-scrambled images; P ≥ 0.95 means the
  correlation is above chance);
* **puncta overlap**: each channel's puncta are found by thresholds or a trained
  classifier (as in wormendosomeAPP), and the share of each channel's puncta that
  overlap the other channel's puncta is reported, with Manders' M1/M2 computed from
  those puncta.

Measurements are made on the **whole 3D stack** (default), on **one slice** of each
deconvolved stack, on a **maximum projection**, or on **single-plane images** given one
slice per file, which are not deconvolved. Optionally a **DAPI channel** marks autofluorescent gut
granules, which are then left out.

It is built on wormendosomeAPP 1.6.0 and shares its stack table, deconvolution, review
window, report, Stats window and figure panels.

## Installing

Download the zip for your computer from the
[latest release](https://github.com/BarthGrant/wormcolocAPP/releases/latest).
No GitHub account is needed. The apps are not signed by Apple or Microsoft, so the
first launch needs one extra step.

**Mac (Apple silicon, macOS 15 Sequoia or later)**

1. Unzip, drag **wormcolocAPP** to Applications and double-click it. macOS blocks
   it; click **Done** (not Move to Trash).
2. Open **System Settings > Privacy & Security** and scroll down to **Security**.
3. Click **Open Anyway** (shown for about an hour after the blocked attempt), enter
   your login password, then click **Open**.

This is needed only once; afterwards it opens normally. Right-click > Open no longer
works for this on current macOS. Alternatively, in Terminal, run once:
`xattr -dr com.apple.quarantine /Applications/wormcolocAPP.app`

**Windows 10/11**

1. Right-click the zip and choose **Extract All**. Keep the whole folder together;
   the program will not run from inside the zip.
2. Double-click **wormcolocAPP.exe** in the extracted folder.
3. If "Windows protected your PC" appears, click **More info**, then **Run anyway**.

On a computer with an NVIDIA graphics card, deconvolution runs on the GPU. To check,
open PowerShell in the extracted folder (Shift+right-click in the folder > Open
PowerShell window here) and run:

```
$env:WORMCOLOC_LOG="$PWD\selftest.txt"; Start-Process .\wormcolocAPP.exe --selftest -Wait; notepad selftest.txt
```

The GPU line should name your card. If it reports an insufficient driver, update the
NVIDIA driver.

## The window

The windows are drawn with Qt, so they look native on Mac and Windows and follow the
system's light or dark mode. Each condition keeps one colour everywhere: the stack table, the Stats graphs,
the report and the figure panels. Colours are a colour-blind-safe set, in the order the
conditions were added.

The main window is laid out in the order of the work, each step a card with a status
(✓ done, • to do, ! needs attention):

1. **Add stacks and set conditions** - drag `.nd` files, stacks or folders onto the
   table (or *Add files* / *Add folder*); check the table.
2. **Channels and microscope** - channel 1 and channel 2 (and an optional DAPI
   channel), each with its own microscope preset, so each is deconvolved with the PSF
   of its own wavelength. If a channel (by its name, or the emission wavelength
   recorded in the file) is red (or GFP) but its optics are set for the other colour,
   a red warning appears with a one-click fix: the PSF, and so the deconvolution, would
   otherwise be wrong. **Experiment presets** save every setting under a name (e.g.
   *FIRE-pHLy ALM*, *RAB-7 intestine*) and set them all again in one click; *Export* /
   *Import* share them as files.
3. **Analysis** - deconvolution, what to measure on (whole 3D stack, one slice of each
   stack, maximum projection, or single-plane images without deconvolution), and
   whether outlines start from an automatic outline. Optics,
   wavelengths, iterations, puncta thresholds, puncta overlap and the Costes test
   settings are under *Advanced settings*. Rest the pointer on a setting for an explanation.
4. **Run** - the line beside *Run analysis* says what must be fixed first, or that the
   run is ready. Run shows a summary (images, conditions, channels, microscopes, pixel
   size, deconvolution, expected time) before anything starts.
5. **Results** - the report opens by itself when a run finishes; Stats, figure panels
   and the results folder are here.

At start the app checks GitHub (at most once a day) for a newer version and offers to
download it; *Help > Check for updates at start* switches this off. Nothing but the
request for the latest release is sent.

### Blind review

Tick **blind review** (step 3) to see the images in random order, with their file
names and conditions hidden, while outlining, setting thresholds and excluding images.
The results are saved with the real names and conditions as usual, and the methods
paragraph says the review was blind. The main window still lists the files, so for full
blinding have someone else set up the run.

### Review window keys

C centre · D draw · A add · E erase · H pan · P paint puncta · B paint background ·
1 / 2 choose the channel whose puncta you are setting · \+ / − zoom · 0 whole image ·
V switch image (merge / each channel / before deconvolution / DAPI) · Return accept.
On a trackpad two fingers pan and a pinch zooms; on a mouse the wheel zooms.

## Quality checks

Every stack is checked while it is read: saturated pixels, a dim signal (the brightest
point, after a 3×3 median filter removes single hot pixels, against the noise; red
below 4×, amber below 8×), the sharpest slice at the top or bottom of the stack (the
stack may not cover the cell), drift or movement between the top and bottom of the
stack, and a failed deconvolution. The flags appear above the image in the review
window, on the image's card in the report (red for problems, amber for notes) and in
`per_animal.csv` (`qc_flags`, `qc_bad`); Stats counts images with red flags as
*flagged*, so they can be marked or left out. **Exclude image...** in the review window
leaves an image out with a reason (out of focus, damaged cell, wrong cell, ...), which
is listed in the report and `excluded.csv`.

## Running it

```
python app.py                         the window
python app.py --selftest              check the installation
python app.py --make-psf blind --input stack.stk --output session_PSF.tif
python app.py --make-psf beads --input beads.nd --output beads_PSF.tif --bead-nm 100
python app.py --cli --input FOLDERS --output RESULTS --outlines earlier/thresholds.csv
```

Every analysis setting is also a command-line option (`--channel1 GFP`,
`--channel2 Red`, `--z-projection stack`, `--costes-randomizations 100`, `--na 1.4`,
`--psf-mode session`, `--psf-file session_PSF.tif`, `--psf-file2 red_PSF.tif`,
`--dapi-channel DAPI`, ...), or comes from `--preset`
(settings saved from the window). On the command line outlines are re-used from an
earlier run, since they are drawn by hand.

## Input

* **`.nd` files** (MetaMorph multi-dimensional acquisition): every stage position
  (and time point) becomes one image; its wavelengths are its channels, found as
  `<name>_w1GFP_s1.STK` etc. next to the `.nd`.
* **`.stk`** stacks, and **multi-page MetaSeries `.tif`** stacks. Loose stacks are
  paired into channels by name: `Worm1_w1GFP.stk` + `Worm1_w2Red.stk` +
  `Worm1_w3DAPI.stk`.
* **Multi-channel TIFFs**: FIJI/ImageJ hyperstacks and OME-TIFFs are split into their
  channels (named from the OME metadata, or C1, C2, ... for ImageJ files); pixel size
  and z step come from the file's calibration. An OME-TIFF with several images gives
  one image per series.
* **Nikon `.nd2`, Zeiss `.czi`, Leica `.lif`**: each stage position (`.nd2`), scene
  (`.czi`) or series (`.lif`) becomes one image, with its channels, pixel size, z step
  and (for `.nd2` and `.czi`) emission wavelengths read from the file. Tiled `.czi`
  scans are stitched as Zen stores them; for a `.lif` mosaic only the first tile is
  used; line scans and lambda scans in a `.lif` are skipped.
* For every format only the **first time point** of a time series is used, and the
  table says so.
* **Folders** are searched for all of these.

**The stack table** lists every image before anything runs: its condition, channels,
slices, pixel size, z step and a check. Problems (no pixel size, no z step when
deconvolving, a missing channel, an `.nd` whose stacks are not found) are shown in red
at the top, and the summary line counts images per condition. An `.nd` looks for its
stacks next to it, then in the folder above it; if they are somewhere else, use **Find
missing stacks...** and point to that folder.

**Conditions** (genotypes, treatments) come from each image's folder name, its file
name (`WT_1`, `WT_2` -> `WT`), or none. Select rows and use **Set condition...** (or
double-click a row) to type a condition. The condition is written to the
`condition` column of `per_animal.csv` and used by Stats.

Pixel size and z step are read from each file (STK UIC tags; MetaSeries plane
metadata; `.nd` ZStepSize). If a file does not record them, enter them under
*if not in the file* — nothing is assumed silently. Files from other programs
(`_deconvolved`, AutoQuant output) are skipped.

## Channels

* **channel 1** and **channel 2**: the two markers (part of each name, e.g. `GFP` and
  `Red`). tM1 and M1 are "channel 1 that colocalizes with channel 2", tM2 and M2 the
  reverse. If they are left empty and each image has exactly two channels besides
  DAPI, those two are used.
* **DAPI (optional)**: a channel in which gut granules are bright (405 nm excitation).
  Inside the drawn outline the granules are found by Otsu's threshold of the DAPI
  signal (never below median + 3 SD, so granule-free tissue loses nothing), cleaned
  and dilated by 0.3 µm. Granule pixels are left out of every colocalization measure,
  and any punctum that touches a granule is not counted. The QC picture outlines the
  granules in orange; `granule_area_fraction` and `ch1/ch2_granule_objects_dropped`
  are reported. Leave it empty for coelomocytes, hypodermis or neurons.

**Chromatic shift** between the channels is not corrected; check it once with
multicolour beads if colocalization of very small objects matters.

## Deconvolution

Richardson–Lucy maximum-likelihood deconvolution in 3D (the Poisson model of a
photon-counting camera), accelerated, with the camera background as part of the
model and optional total-variation regularisation (*noise*: none / low / medium /
high). Signal is conserved: on simulated stacks the deconvolved signal matched the
true object to within 3% at the default 40 iterations. It is an open
re-implementation of the same family of methods AutoQuant uses, not AutoQuant's code:
results are similar in kind but not identical.

**The PSF** — three choices:

1. **Session PSF (recommended for comparing conditions).** Made once per imaging
   session with **Make session PSF...** and used unchanged for every stack, so every
   condition is deconvolved identically:
   * *from beads*: sub-resolution beads (e.g. 100 nm) imaged like the samples; isolated,
     unsaturated beads are centred and averaged. On simulated beads the averaged PSF
     matched the true PSF's widths to within 1%.
   * *blind, from a representative stack*: the stack's own small, isolated puncta are
     centred, and the optical model (below) is fitted to them — the amount of
     spherical aberration shared by all puncta, with each punctum's own size fitted
     separately so that larger endosomes do not widen the PSF. On simulated stacks
     with aberrations of −0.4 to +0.6 waves it recovered the aberration to within
     0.05 waves, and deconvolution with the estimated PSF was as good as with the true
     one. Choose a stack with many small, separate puncta.
   A session PSF is saved as a TIFF with its optics and source; it is resampled
   automatically to stacks taken with another pixel size or z step.
2. **Theoretical**: computed from the optics (NA, immersion index, emission and
   excitation wavelengths, pinhole and magnification for the spinning disk) without
   aberration. Good when the sample is thin and index-matched.
3. **Blind, each stack**: every stack gets its own PSF estimate. Quick, but the PSF
   then differs between stacks, which can create differences between conditions that
   are not biological; prefer a session PSF for comparisons.

**The optical model**: scalar pupil-function PSF with aplanatic apodisation, computed
on a 3× finer grid and binned to camera pixels; for a spinning disk the excitation PSF
times the emission PSF blurred by the pinhole (pinhole diameter / magnification in the
sample), plus the light that passes neighbouring pinholes on the disk (*pinhole
leak*: that share of the PSF is the widefield emission PSF). Spherical aberration
(primary, Zernike Z₄⁰) is the free parameter of the blind fit; when the fit is poor
(fewer than 10 usable puncta or misfit above 0.4) the aberration-free PSF is used and
the report says so.

**Microscope**: choose a preset for each channel (Grant lab X-Light V2, 100x/1.46 oil,
GFP or red filters; with a preset, the filters follow the channel's name). The two
channels share the objective and disk; their excitation and emission wavelengths are
set separately, and each channel can have its own session PSF. The optics,
iterations and noise are under **Advanced**; changing any of them shows "custom".

**Defaults** are the Grant lab spinning disk: CrestOptics X-Light V2, single-pattern
disk with 60 µm pinholes, 100×/1.46 oil objective, LDI 470 nm excitation with a Chroma
519/26 emission filter for GFP (for the red channel use 555 nm and 595 nm), pinhole
leak 0.5, noise *high*. The z step is read from the stage positions MetaMorph records
in each file. The pinhole leak of 0.5 was chosen on real RAB-7 ALM stacks (it removes
the out-of-focus haze about as well as AutoQuant); a bead stack would measure it.

**Checked against AutoQuant** on two RAB-7 ALM stacks (Dec 2026): correlation of the
deconvolved maximum projections with AutoQuant's 0.92 and 0.93 (raw: 0.78 and 0.82).

**Where it runs**: on an NVIDIA GPU (CUDA, Windows build) or an Apple GPU (Metal, Mac
build) when one is found, otherwise on all CPU cores. A GPU is used only after a test
convolution on it matches the CPU; the self-test prints which was found and how long a
test stack takes on each. Untick *use GPU if available* (or set WORMCOLOC_GPU=off)
to force the CPU. The report records where each run was computed.

**What is measured** (*Measure on*):

* **whole stack (3D)**, the default: every voxel inside the outline, through all
  slices, is used; puncta are 3D objects (26-connected). The review window shows the
  maximum projection, and a threshold set there selects exactly the voxels whose
  projection it selects. Projections mix signals from different depths and inflate
  colocalization, so 3D is the safer choice for comparisons.
* **one slice**: the review window opens on the sharpest slice and has a **Slice**
  slider ([ and ] step through the slices); the slice used is recorded in
  `per_animal.csv` (`measured_on`, e.g. "slice 8") and in `thresholds.csv`, so re-used
  outlines are measured on the same slice.
* **maximum projection**: for comparison with older 2D analyses.
* **single-plane images** (new in 1.1.0): each file (or each channel of a file) is one
  optical section, for example a plane exported from MetaMorph or FIJI. They are
  measured as acquired, with the camera background subtracted and **no
  deconvolution** (the *Deconvolve* box is greyed out; no z step is needed). Pair the
  channels by name as for stacks (`Worm1_w1GFP.tif` + `Worm1_w2Red.tif`). A file that
  is a stack is flagged in the table: for one slice of a stack, deconvolved, use *one
  slice of each stack* instead. With any other choice, a single-plane image added
  among stacks is also measured without deconvolution, and the table says so. The deconvolved stack is saved
(32-bit, calibrated) in `deconvolved/`.

**No deconvolution**: untick *Deconvolve* to analyse stacks as recorded (camera
background subtracted); no z step is needed then. Enter the pixel size under *if not in
the file* when the file does not record it.

## Outlines and puncta

**Results go in** a new dated folder for each run (e.g.
`wormcoloc_results_2026-12-22`) inside the folder you choose, unless you untick that;
writing into a folder that already holds other files asks first. If an earlier results
folder there covers some of the same stacks, the app offers to continue it.

**Run analysis** first reads and deconvolves both channels of every stack, which can
run unattended: the status line shows the time left, and when all are done the Mac
shows a notification (Windows beeps) and the window comes to the front. Then the
outlines are drawn. `thresholds.csv` is updated after every image, so if you stop
part-way, the next run into the same folder re-uses the deconvolutions and the outlines
already drawn and asks only for the rest. Every deconvolved stack is saved in
`deconvolved/` as `<image>_<channel>_deconvolved.tif`, a 32-bit TIFF that opens in FIJI
with its pixel size and z step, with a `.json` recording the PSF, optics, iterations
and noise used. A later run re-uses these stacks as long as the raw stack and that
channel's deconvolution settings are unchanged; stacks made with other settings are
moved to `deconvolved/earlier_settings/`.

The review window then opens for each image in turn, showing the **red/green merge**
(yellow where both are bright) or either channel. **0. View**: click the cell of
interest to centre it and zoom in, then **View set**; the zoom and brightness are kept
for the following images. Draw the tissue outline (*Draw*, then *Add* / *Erase*), or
press **Auto outline**, which finds the cell body near the centre of the view and
leaves out structures thinner than 1.6 µm, such as neurites. One outline is used for
both channels and every slice.

Then choose each channel's puncta (switch with the **channel 1 / channel 2** buttons or
keys 1 and 2): **Thresholds** (lower: median + k·SD of the outline, upper optional) or
a **Classifier** you train by painting that channel's puncta and background (*Train*,
*Check*). The preview shows what will be counted in each channel and gives a live
Pearson's r, tM1/tM2 and puncta overlap for the outline. The puncta matter only for the
puncta-overlap measures and M1/M2; Pearson, Spearman, tM1/tM2 and the Costes test use
the intensities inside the outline and are not changed by them.

Outlines are saved in `rois/` and listed in `thresholds.csv` with each channel's
threshold or classifier; **Re-use outlines...** applies them again to a later run.

## Colocalization measures

All are computed inside the outline (gut granules removed), on the deconvolved images.

| column | what it is |
|--------|-----------|
| `pearson_r` | Pearson's correlation of the two channels over all outline pixels (voxels in 3D), no threshold |
| `spearman_r` | Spearman's rank correlation; less driven by a few very bright pixels |
| `costes_t1`, `costes_t2` | Costes' automatic thresholds: walking down Coloc 2's orthogonal-regression line until Pearson's r of the pixels below the thresholds falls to zero. Coloc 2's own *Costes* stepper also stops the first time r rises between steps, which on deconvolved stacks often happens next to the maximum and leaves tM1/tM2 near zero; that stop is not used here (the result is what Coloc 2's *Bisection* option finds when r falls steadily). In deconvolved 3D stacks r below the thresholds often never reaches zero; the thresholds are then put where it is lowest and `costes_note` says so (shown on the image's card in the report) |
| `tM1` | Manders' M1 with Costes thresholds: share of channel 1 intensity in pixels where channel 2 is above its threshold |
| `tM2` | the same for channel 2 over channel 1 |
| `pearson_r_above_thr` | Pearson's r over pixels above either threshold |
| `costes_P` | Costes' significance: the measured r against block-scrambled copies of channel 1 (blocks the size of the PSF, smoothed, as in Coloc 2); P ≥ 0.95 means above chance. `costes_p_random` is the plain share of scrambled images reaching the measured r |
| `M1_segmented`, `M2_segmented` | Manders' M1/M2 using each channel's puncta (thresholds or classifier) instead of Costes' thresholds |
| `frac_ch1_puncta_overlapping_ch2`, `frac_ch2_puncta_overlapping_ch1` | share of each channel's puncta that overlap a punctum of the other channel (any overlap, or at least the share set under *Advanced*) |
| `n_puncta_ch1`, `n_puncta_ch2`, `n_ch1_puncta_overlapping_ch2`, ... | the counts behind those shares |

Following the lab's colocalization protocols, the area of overlap of two thresholded
masks is **not** reported as a Manders coefficient: Manders' coefficients are
intensity-weighted. `costes_ok` is false (and the report says why) when Costes'
thresholds could not be found, e.g. a channel with almost no signal in the outline.

## Outputs

| file | contents |
|------|----------|
| `per_animal.csv` | one row per image: the colocalization measures above, both channels' names, what was measured on, outline area, granule fraction, each channel's mean in the outline, puncta settings, and each channel's deconvolution (PSF source, FWHM, iterations) |
| `per_object.csv` | one row per punctum of either channel: channel, size, intensity, position, and whether it overlaps the other channel's puncta |
| `deconvolved/*_<channel>_deconvolved.tif` (+ `.json`) | deconvolved z-stacks of each channel, 32-bit, calibrated, for figures |
| `images/*_QC.png` | each channel with the outline and its puncta, the merge, and the 2D histogram of the two channels with the regression line and Costes thresholds |
| `thresholds.csv`, `rois/` | outlines and thresholds, for re-use |
| `report.html` | a draft Methods paragraph, settings, per-condition summary, excluded images, every image's close-up of its outline and puncta, QC picture and quality flags |
| `methods.txt` | the draft Methods paragraph: deconvolution of each channel, what was measured on, outlines, the colocalization measures and Costes test, puncta segmentation, exclusions, n per condition, software version; fill in the parts in [brackets] |
| `excluded.csv` | images left out in the review, with the reason and their quality flags |
| `run_settings.txt` | every parameter, the PSF, each image's files |

**Open in Stats** compares conditions (rank or t tests, figures); it opens with graphs
of Pearson's r, tM1, tM2, puncta overlap, M1/M2 and Spearman's r.

**Make figure panels...** turns the deconvolved stacks of a results folder into figure
panels: the red/green **merge** or either channel alone (in a chosen colour), as a
maximum or sum projection or one slice (by default the slice measured for each image),
with **the same display range for every panel** (one per channel, automatic from all
images pooled, or set by hand for a single channel), a scale bar, and optionally
cropped to each drawn outline. It writes one RGB TIFF per
image, a contact sheet (PDF and PNG) grouped by condition, and `panels_settings.txt`
with the display range, projection and scale bar for the figure legend, into
`figure_panels/`.

## Reading the numbers

Pearson's r and Spearman's r run from −1 to 1; tM1, tM2, M1, M2 and the overlap shares
from 0 to 1. Look at the 2D histogram in each image's QC picture: a single cloud along
the regression line supports a correlation, two separate arms (one per channel) mean
the markers share some compartments but not others, which tM1/tM2 and the puncta
overlap describe better than r. Deconvolution sharpens both channels and usually
lowers spurious colocalization from blur; compare conditions only within one run's
settings, and report the Costes P with the coefficients.

## Building

Mac: double-click `build_mac.command` (installs MLX for Metal when it is available for
your Python). Windows and Mac builds are made by GitHub Actions on a `v*` tag; each
runs the self-test inside the built program. The Windows build bundles CuPy with the
CUDA runtime, NVRTC, cuFFT, cuBLAS and cuRAND (about 1 GB more); it needs a recent NVIDIA driver on
the machine and nothing else. The build machines have no GPU, so the GPU path is first
tested by running the self-test on the workstation.
