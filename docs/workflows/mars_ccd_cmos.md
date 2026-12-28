# MARS CCD/CMOS Data Reduction Workflow

**Beamline**: MARS (HFIR)
**Detector**: CCD/CMOS camera
**Beam Type**: Continuous (no TOF)
**Applications**: nR (radiography), nCT (computed tomography), nGI (grating interferometry)

---

## Pipeline Flowchart

```mermaid
flowchart TD
    subgraph Input["1. Data Loading"]
        A1[TIFF/FITS] --> A[Load Sample]
        A2[TIFF/FITS] --> B[Load Open Beam]
        A3[TIFF/FITS] --> C[Load Dark Current]
        subgraph ROI["ROI Crop, Each Frame As It Is Read"]
            D{ROI Specified?}
            E[Keep ROI of Each Frame]
            F[Full Frame]
        end
    end

    subgraph RunCombine["2. Run Combining"]
        RC1{Multiple Runs?}
        RC2[Aggregate Data]
        RC3[Single Run]
    end

    subgraph Prepare["3. Reference Preparation"]
        G[Average Dark → 2D]
        H[Average OB → 2D]
    end

    subgraph PixelDetect["4. Dead Pixel Detection"]
        PD[Identify Zero-Count Pixels]
        PM[Dead Pixel Mask]
    end

    subgraph Gamma["5. Gamma Filtering"]
        GF[Detect Gamma Spikes]
        GR[Replace with Median]
    end

    subgraph DarkCorr["6. Dark Correction"]
        DC1["Sample_corr = Sample - Dark"]
        DC2["OB_corr = OB - Dark"]
    end

    subgraph Norm["7. Normalization"]
        N["T = Sample_corr / OB_corr"]
    end

    subgraph UQ["8. Experiment Error"]
        UQ1[Poisson Statistics]
        UQ2[Error Propagation]
    end

    subgraph Output["9. Output"]
        O1[Transmission 3D]
        O2[Uncertainty 3D]
        O3[Dead Pixel Mask]
        O4[Metadata]
    end

    A --> D
    B --> D
    C --> D
    D -->|Yes| E
    D -->|No| F
    E --> RC1
    F --> RC1
    RC1 -->|Yes| RC2
    RC1 -->|No| RC3
    RC2 --> Prepare
    RC3 --> Prepare
    G --> PD
    H --> PD
    PD --> PM
    PM --> Gamma
    GF --> GR
    Gamma --> DarkCorr
    DC1 --> N
    DC2 --> N
    N --> UQ1
    UQ1 --> UQ2
    UQ2 --> O1
    UQ2 --> O2
    PM --> O3
    O1 --> O4
    O2 --> O4
    O3 --> O4

    style Input fill:#e1f5ff
    style RunCombine fill:#f5e1ff
    style ROI fill:#fff4e1
    style Prepare fill:#e1ffe8
    style PixelDetect fill:#ffe1e1
    style Gamma fill:#ffe1cc
    style DarkCorr fill:#e1ffe1
    style Norm fill:#e1ffe1
    style UQ fill:#ffe1cc
    style Output fill:#f5e1ff
```

---

## 1. Inputs

| Input | Format | Required | Description |
|-------|--------|----------|-------------|
| Sample images | TIFF/FITS stack | Yes | Raw neutron transmission images |
| Open Beam (OB) | TIFF/FITS stack | Yes | Reference without sample |
| Dark Current | TIFF/FITS stack | No | Electronic noise baseline (beam off). Optional — omit `dark_paths` (or pass `[]`) to skip dark correction. |
| ROI | (x0, y0, x1, y1) or `ROI` | No | Rectangular region of interest to **crop**. Each frame is cropped as it is read, before runs are combined, so memory scales with the ROI rather than the detector. Cropping is rectangle-only; to restrict *statistics* to an arbitrary shape use a `MaskROI` with `background_roi=`/`air_roi=` instead. |

**Arbitrary-shape regions.** The region-statistics parameters (`background_roi` and the VENUS
pipelines' `air_roi`) accept a `MaskROI` — a pixel **selection** mask the same size as the
image, where 1 marks a pixel *inside* the region (note: the opposite polarity of scipp's
exclusion masks). Draw the region in e.g. ImageJ, save it as TIFF/PNG, and load it directly;
rectangles and masks can be pooled together for `background_roi`. Cropping (`roi=`) stays
rectangle-only — an arbitrary shape has no rectangular crop:

```python
from pathlib import Path

from neunorm.data_models import MaskROI
from neunorm.data_models.roi import ROI
from neunorm.pipelines.mars_ccd import run_mars_ccd_pipeline

region = MaskROI.from_file("background_mask.tif")  # nonzero pixels = in the region
transmission = run_mars_ccd_pipeline(
    sample_paths=[...],
    ob_paths=[...],
    output_path=Path("out.h5"),
    background_roi=[region, ROI(x0=0, y0=0, width=64, height=64)],  # pooled together
)
```

`output_path` may be a `str` or a `Path`. Its suffix selects the writer (`.h5`/`.hdf5` for HDF5,
`.tif`/`.tiff` for TIFF) and is checked before any input is read, so an unsupported suffix fails at
once rather than after the processing work is done.

**Metadata** (from files or user):
- Acquisition time per image (`ExposureTime`). Sample and open beam must have the same one, see below.
- Detector gain settings

**Exposure times.** The pipeline divides counts and does not correct for the exposure time. When the
`ExposureTime` of sample and open beam differ by more than `metadata_match_atol` (default 0), it stops
with an error that names both times. With `background_roi` it continues with a warning. The difference then
cancels only without a dark frame. A dark frame can match only one of the two times, so the subtraction
leaves an error: 30 s sample, 60 s open beam and 60 s dark with a dark rate of 5% of the beam give 0.474 for a
transmission of 0.5. Use equal times when dark correction matters.

An image without a readable time is left out of the comparison: the known times are still compared, and the
run warns how many are missing, also with `background_roi`. Several runs of one kind with a missing or
unreadable time stop when they are combined, as do runs with different times. When no image of the sample or of the open beam has a time,
nothing can be compared and the run warns. When one TIFF file of a run lacks the tag, all images of that run
count as missing, because a tag is read only when every file of the run has it.

---

## 2. Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Load Data                                              │
│  ────────────────                                               │
│  • Load Sample stack → 3D array (N_images, y, x)                │
│  • Load OB stack → 3D array (N_ob, y, x)                        │
│  • Load Dark Current stack → 3D array (N_dark, y, x)            │
│  • Validate uncropped frame sizes as each family loads:         │
│    runs of a family must match its first run's (N, y, x);       │
│    OB and dark (y, x) must match the sample's; N_ob and N_dark  │
│    may differ from N_images                                     │
│  IF ROI specified, as each frame is read:                       │
│    • Keep only the ROI: frame[y0:y1, x0:x1]                     │
│    • Only the ROI is stored; memory scales with the ROI         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Run Combining (Optional)                               │
│  ────────────────────────────────                               │
│  IF multiple runs provided:                                     │
│    • Aggregate sample images across runs                        │
│    • Aggregate OB images across runs                            │
│    • Aggregate dark images across runs                          │
│    • Average ExposureTime across runs (normalize_by_runs=True)  │
│                                                                 │
│  Compare ExposureTime of sample and OB:                         │
│    • Different: stop, or warn if background_roi is given        │
│      (exact only without a dark frame)                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: Prepare Reference Images                               │
│  ────────────────────────────────                               │
│  • Average dark images: Dark_avg = mean(Dark, axis=0) → 2D      │
│  • Average OB images: OB_avg = mean(OB, axis=0) → 2D            │
│  • (Or use median for robustness against outliers)              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: Dead Pixel Detection                                   │
│  ────────────────────────────                                   │
│  • Identify Sample pixels with zero total counts, summed over   │
│    the image-stack dimension (N_image)                          │
│  • dead_mask = (Sample.sum(N_image) == 0)                       │
│  • Output: 2D boolean mask                                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: Gamma Filtering                                        │
│  ───────────────────────                                        │
│  CRITICAL for MARS (SANS beamline contamination)                │
│                                                                 │
│  FOR each image in Sample stack:                                │
│    • Detect gamma spikes (outliers > threshold)                 │
│    • Replace with local median (3x3 neighborhood)               │
│                                                                 │
│  (Gamma filtering is applied to the Sample only, not the OB.)   │
│                                                                 │
│  Methods:                                                       │
│    a) Automatic: threshold = data_max * factor                  │
│    b) Manual: user-specified threshold                          │
│    c) Statistical: z-score based outlier detection              │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: Dark Current Correction                                │
│  ───────────────────────────────                                │
│  FOR each image i in Sample stack:                              │
│    Sample_corr[i] = Sample[i] - Dark_avg                        │
│                                                                 │
│  OB_corr = OB_avg - Dark_avg                                    │
│                                                                 │
│  Handle negative values:                                        │
│    • Clip to zero OR                                            │
│    • Flag as invalid                                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: Normalization                                          │
│  ─────────────────────                                          │
│  FOR each image i:                                              │
│                                                                 │
│    T[i] = Sample_corr[i] / OB_corr                              │
│                                                                 │
│  Handle division:                                               │
│    • dead_mask carried as a scipp mask (not NaN-filled)         │
│    • Where OB_corr == 0: T is inf/nan (division artifact only)  │
│                                                                 │
│  Formula:                                                       │
│    T = (I_sample - I_dark) / (I_OB - I_dark)                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8: Experiment Error Propagation                           │
│  ────────────────────────────────────                           │
│  Poisson statistics for CCD counts:                             │
│    σ_sample = √(Sample)                                         │
│    σ_OB = √(OB_avg)                                             │
│    σ_dark = √(Dark_avg)                                         │
│                                                                 │
│  Error propagation through subtraction and division. The same  │
│  dark is shared by numerator and denominator, so its variance   │
│  is counted ONCE (issue #142): independent propagation is       │
│  corrected by subtracting the over-counted term                 │
│  2·S_corr·σ_D² / OB_corr³ from Var(T).                          │
│                                                                 │
│    Var(T) = σ_S²/OB_corr² + S_corr²·σ_OB²/OB_corr⁴              │
│             − 2·S_corr·σ_D² / OB_corr³                          │
│                                                                 │
│  Where (σ_S², σ_OB² already include σ_D² from the subtraction):│
│    S_corr = Sample - Dark                                       │
│    OB_corr = OB - Dark                                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 9: Output                                                 │
│  ────────────                                                   │
│  • Transmission: 3D array (N_images, y, x) or (θ, y, x) for CT  │
│  • Experiment Error: 3D array (same shape as Transmission)      │
│  • Dead Pixel Mask: 2D boolean array (y, x)                     │
│  • Metadata: processing parameters, provenance                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Output Specification

| Output | Dimensions | dtype | Description |
|--------|------------|-------|-------------|
| Transmission | (θ, y, x) | float32 | Normalized transmission values |
| Experiment Error | (θ, y, x) | float32 | Propagated uncertainty (1σ) |
| Dead Pixel Mask | (y, x) | bool | True = dead pixel |
| Metadata | dict | - | Processing provenance |

The pipeline computes in **float32 end-to-end** — TIFF/FITS images are loaded as
float32 and all processing (combine, dark correction, normalization, uncertainty
propagation) stays float32. float32 is sufficient for neutron imaging (16-bit
detectors) and halves the in-memory footprint of large stacks.

**Metadata contents**:
- Input file paths (sample, OB, and dark if dark correction applied)
- Whether gamma filtering was applied (`gamma_filter_applied`)
- Whether dark correction was applied (`dark_correction_applied`)
- Processing timestamp
- ROI applied (if any)
- Software version

---

## 4. Decision Points

| Step | Decision | Options |
|------|----------|---------|
| 1 | ROI needed? | Crop each frame as it loads, or full frame |
| 2 | Multiple runs? | Combine or single run |
| 3 | OB averaging | Mean vs Median |
| 5 | Gamma filter method | Automatic / Manual / Statistical |
| 6 | Negative value handling | Clip to zero / Flag invalid |

---

## 5. Development Components

### Required Modules

| Component | Purpose | Priority |
|-----------|---------|----------|
| `loaders.tiff_loader` | Load TIFF stacks | P0 |
| `loaders.fits_loader` | Load FITS stacks | P0 |
| `loaders.stack_loader` (`roi=`) | Crop each frame to the ROI as it loads | P1 |
| `processing.run_combiner` | Aggregate multiple runs | P1 |
| `tof.pixel_detector` | Identify dead pixels | P0 |
| `filters.gamma_filter` | Remove gamma contamination | P0 |
| `processing.dark_corrector` | Subtract dark current | P0 |
| `processing.normalizer` | Compute transmission | P0 |
| `processing.uncertainty_calculator` | Error propagation | P0 |
| `exporters.hdf5_writer` / `exporters.tiff_writer` | Write results | P0 |

### Data Models

```
InputData:
  - sample: NDArray[float32]  # (N, y, x)
  - open_beam: NDArray[float32]  # (N_ob, y, x)
  - dark_current: NDArray[float32]  # (N_dark, y, x)
  - roi: Optional[Tuple[int, int, int, int]]
  - metadata: Dict

ProcessedData:
  - transmission: NDArray[float32]  # (N, y, x)
  - uncertainty: NDArray[float32]  # (N, y, x)
  - dead_pixel_mask: NDArray[bool]  # (y, x)
  - metadata: Dict
```

---

## 6. Validation Criteria

- [ ] Transmission values in expected range (typically 0-1, may exceed 1 due to scattering)
- [ ] inf/nan only at zero-denominator (OB) pixels; masks are preserved, not value-filled
- [ ] Uncertainty > 0 for all valid pixels
- [ ] Dead pixel mask correctly identifies zero-count pixels
- [ ] Gamma filtering removes spikes without affecting valid data
