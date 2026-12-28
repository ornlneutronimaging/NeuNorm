# VENUS TPX1 Data Reduction Workflow

**Beamline**: VENUS (SNS)
**Detector**: Timepix1 (TPX1)
**Beam Type**: Pulsed with TOF
**Data Mode**: Histogram (frame-mode, TOF bins fixed at acquisition)
**Input Format**: TIFF stacks (efficiency-corrected)
**Applications**: Bragg edge imaging, resonance imaging, hyperspectral nCT

---

## Data Flow Overview

```
EXTERNAL (Auto-Reduction):
  TPX1 Detector → FITS (raw histogram) → Efficiency correction → TIFF stacks

NeuNorm Pipeline:
  Input: TIFF stacks (TOF, y, x) - efficiency-corrected, TOF bins fixed
```

---

## Pipeline Flowchart

```mermaid
flowchart TD
    subgraph Input["1. Data Loading (TIFF)"]
        A1[TIFF Stack] --> A[Load Sample TOF,y,x]
        A2[TIFF Stack] --> B[Load OB TOF,y,x]
        A3[Metadata] --> C[Load per-image TOF values]
        A4[DAQ] --> M[Load proton_charge, duration]
        subgraph ROI["ROI Crop, Each Frame As It Is Read"]
            D{ROI Specified?}
            E[Keep ROI of Each Frame]
            F[Full Frame]
        end
    end

    subgraph RunCombine["2. Run Combining"]
        RC1{Multiple Runs?}
        RC2[Sum then divide by run count; avg metadata]
        RC3[Single Run]
    end

    subgraph PixelDetect["3. Dead Pixel Detection"]
        PD[Sum OB over TOF → Identify Zeros]
        PM[Dead Pixel Mask 2D]
    end

    subgraph Stats["4. Statistics Analysis"]
        ST1[Count per TOF Bin]
        ST2[SNR Analysis]
        ST3[Rebinning Recommendation]
    end

    subgraph Rebin["5. Rebinning (Optional)"]
        RB1{Rebin?}
        RB2[Combine N Adjacent TOF Bins]
        RB3[Spatial Binning NxN]
        RB4[Keep Original]
    end

    subgraph BeamCorr["6. Beam Correction"]
        BC1["f = p_charge_OB / p_charge_Sample"]
        BC2["Shutter counts correlation check"]
    end

    subgraph Norm["7. Normalization"]
        N["T(TOF) = Sample(TOF) / OB(TOF) × f"]
    end

    subgraph AirCorr["8. Air Region Correction (Optional)"]
        AC1{Air ROI?}
        AC2["T_final = T / mean(T_air)"]
        AC3[Skip]
    end

    subgraph UQ["9. Experiment Error"]
        UQ1[Poisson per TOF bin]
        UQ2[p_charge σ]
        UQ3[Error Propagation]
    end

    subgraph Output["10. Output"]
        O1[Transmission 3D TOF,y,x]
        O2[Uncertainty 3D]
        O3[tof coordinate]
        O4[Dead Pixel Mask]
        O5[Metadata]
    end

    A --> D
    B --> D
    D -->|Yes| E
    D -->|No| F
    E --> RC1
    F --> RC1
    C --> RC1
    M --> RC1
    RC1 -->|Yes| RC2
    RC1 -->|No| RC3
    RC2 --> PD
    RC3 --> PD
    PD --> PM
    PM --> ST1
    ST1 --> ST2
    ST2 --> ST3
    ST3 --> RB1
    RB1 -->|TOF| RB2
    RB1 -->|Spatial| RB3
    RB1 -->|No| RB4
    RB2 --> BC1
    RB3 --> BC1
    RB4 --> BC1
    BC1 --> BC2
    BC2 --> N
    N --> AC1
    AC1 -->|Yes| AC2
    AC1 -->|No| AC3
    AC2 --> UQ1
    AC3 --> UQ1
    UQ1 --> UQ2
    UQ2 --> UQ3
    UQ3 --> O1
    UQ3 --> O2
    UQ3 --> O3
    PM --> O4
    O1 --> O5
    O2 --> O5
    O3 --> O5
    O4 --> O5

    style Input fill:#e1f5ff
    style RunCombine fill:#f5e1ff
    style ROI fill:#fff4e1
    style PixelDetect fill:#ffe1e1
    style Stats fill:#e1f5ff
    style Rebin fill:#ffe1f5
    style BeamCorr fill:#e1f5ff
    style Norm fill:#e1ffe1
    style AirCorr fill:#fff4e1
    style UQ fill:#ffe1cc
    style Output fill:#f5e1ff
```

---

## 1. Inputs

| Input | Format | Required | Description |
|-------|--------|----------|-------------|
| Sample data | TIFF stack | Yes | 3D histogram (TOF, y, x), efficiency-corrected |
| Open Beam (OB) | TIFF stack | Yes | 3D reference (TOF, y, x), efficiency-corrected |
| TOF bin edges | Metadata/file | Yes | Time-of-flight bin boundaries (fixed at acquisition) |
| ROI | (x0, y0, x1, y1) | No | Spatial region of interest. Each frame is cropped as it is read, before runs are combined, so memory scales with the ROI rather than the detector. |

**Metadata** (from files or DAQ):

- Acquisition time per frame
- p_charge (proton charge - beam intensity proxy)
- shutter_counts (number of neutron pulses captured per frame)
- Source-to-detector distance (L)

**Key Characteristics**:

- **Frame mode**: Detector operates in frame readout mode with histogram accumulation
- **No dark current correction**: Counting detector (not integrating)
- **Efficiency pre-corrected**: Input TIFFs already have detector efficiency correction applied (external auto-reduction)
- **TOF bins fixed at acquisition**: Rebinning limited to combining adjacent bins
- **Shutter counts**: A metadata field (pulses per frame); **not currently loaded or used** by the TPX1 pipeline

---

## 2. Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Load Data (TIFF Stacks)                                │
│  ───────────────────────────────                                │
│  • Load Sample TIFF stack → 3D array (TOF, y, x)               │
│    (TIFF stack dim N_image renamed to tof; no rotation axis)    │
│  • Load OB TIFF stack → 3D array (TOF, y, x)                    │
│  • Load per-image TOF values → 1D array (N_images,)            │
│  • Load metadata: proton_charge (p_charge), duration            │
│  • Validate uncropped frame sizes as each family loads:         │
│    runs of a family must match its first run's (TOF, y, x);     │
│    OB (y, x) must match the sample's                            │
│  IF ROI specified, as each frame is read:                       │
│    • Keep only the ROI: frame[y0:y1, x0:x1]                     │
│    • Only the ROI is stored; memory scales with the ROI         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Run Combining (Critical for VENUS)                     │
│  ──────────────────────────────────────────                     │
│  IF multiple runs provided (normalize_by_runs=True):            │
│    • Sum histogram data across runs, then divide by run count   │
│      (sample, OB separately) → per-run average                  │
│    • Average proton_charge across runs (sc.mean)                │
│    • Average duration across runs (sc.mean)                     │
│    • Dead pixels detected post-combine, not per run             │
│                                                                 │
│  Note: All runs must have same TOF bin edges                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: Dead Pixel Detection                                   │
│  ────────────────────────────                                   │
│  • Sum OB across TOF dimension: OB_summed = sum(OB, axis=TOF)   │
│  • Identify pixels with zero total counts                       │
│  • dead_mask = (OB_summed == 0)                                 │
│  • Output: 2D boolean mask (y, x)                               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: Statistics Analysis & Rebinning Recommendation         │
│  ──────────────────────────────────────────────────────         │
│  Analyze count statistics per TOF bin:                          │
│                                                                 │
│  FOR each TOF bin t:                                            │
│    • N_counts[t] = sum(OB[t, :, :])  (excluding dead pixels)    │
│    • SNR[t] = √(N_counts[t])                                    │
│                                                                 │
│  Generate recommendation:                                       │
│    • Identify bins with inadequate statistics (SNR < threshold) │
│    • Recommend rebinning factor N (combine N adjacent bins)     │
│    • Or recommend spatial binning (NxN pixels)                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: Rebinning (Optional)                                   │
│  ────────────────────────────                                   │
│  IF rebinning requested:                                        │
│                                                                 │
│  Option A: TOF rebinning (combine N adjacent bins)              │
│    • Sum counts from N adjacent TOF bins                        │
│    • Update TOF bin edges: edges[::N]                           │
│    • Reduces TOF dimension by factor N                          │
│                                                                 │
│  Option B: Spatial rebinning (NxN pixel binning)                │
│    • Sum counts from NxN pixel blocks, over the good pixels     │
│    • A block is masked only when no good pixel is left          │
│    • Reduces (y, x) dimensions by factor N                      │
│    • Preserves TOF resolution                                   │
│                                                                 │
│  Note: Both options can be combined                             │
│  Note: Rebinning sums counts, preserving Poisson statistics     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: Beam Correction                                        │
│  ───────────────────────                                        │
│  PRIMARY correction for VENUS pulsed source                     │
│                                                                 │
│  p_charge correction:                                           │
│    f_beam = p_charge_OB / p_charge_sample                       │
│                                                                 │
│  Note: shutter_counts is not loaded/used by the TPX1 pipeline.  │
│                                                                 │
│  Note: Correction factor applies uniformly across all TOF bins  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: Normalization                                          │
│  ─────────────────────                                          │
│  FOR each TOF bin t:                                            │
│                                                                 │
│    T[t, y, x] = (Sample[t, y, x] / OB[t, y, x]) × f_beam        │
│                                                                 │
│                                                                 │
│  Handle division:                                               │
│    • Dead pixels carried as a scipp mask, not NaN-filled        │
│    • Where OB[t, y, x] == 0: division yields inf/nan (mask      │
│      before calling; not explicitly replaced with NaN)          │
│                                                                 │
│  Formula:                                                       │
│    T(TOF) = [I_sample(TOF) / I_OB(TOF)] × f_beam                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8: Air Region Correction (Optional)                       │
│  ─────────────────────────────────────────                      │
│  Post-normalization refinement if p_charge wasn't sufficient    │
│                                                                 │
│  IF Air ROI specified:                                          │
│    FOR each TOF bin t:                                          │
│      1. Calculate mean transmission in air region:              │
│         <T_air(t)> = mean(T[air_ROI, t])                        │
│                                                                 │
│      2. Scale to ensure air = 1.0:                              │
│         T_final(t) = T(t) / <T_air(t)>                          │
│                                                                 │
│  Note: Always averages over (x, y); other dims (e.g. TOF) are   │
│        preserved, so scaling is per-TOF-bin (no mode option)    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 9: Experiment Error Propagation                           │
│  ─────────────────────────────────────                          │
│  Sources of uncertainty:                                        │
│    • Poisson: σ_N = √(N) for counts per TOF bin                 │
│    • p_charge: σ_p (Gaussian, from DAQ measurement)             │
│    • Air region: σ_air (if air correction applied)              │
│                                                                 │
│  Error propagation per TOF bin:                                 │
│                                                                 │
│    σ_T(TOF) = T(TOF) × √[ 1/N_sample(TOF) + 1/N_OB(TOF) +       │
│                           (σ_p_sample/p_sample)² +              │
│                           (σ_p_OB/p_OB)² ]                      │
│                                                                 │
│  Note: For rebinned data, counts are summed so σ = √(sum)       │
│  If air correction: add (σ_air/<T_air>)² term                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 10: Output                                                │
│  ────────────                                                   │
│  • Transmission: 3D array (TOF, y, x)                           │
│  • Experiment Error: 3D array (same shape)                      │
│  • tof coordinate: one TOF value per image (written by name)    │
│  • Dead Pixel Mask: 2D boolean array (y, x)                     │
│  • Metadata: processing parameters, provenance                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Output Specification

| Output | Dimensions | dtype | Description |
|--------|------------|-------|-------------|
| Transmission | (TOF, y, x) | float32 | TOF-resolved transmission |
| Experiment Error | (TOF, y, x) | float32 | Propagated uncertainty (1σ) |
| tof coordinate | (N_images,) | float64 | One TOF value per image (written by coord name) |
| Dead Pixel Mask | (y, x) | bool | True = dead pixel |
| Metadata | dict | - | Processing provenance |

**Metadata contents**:

- Input file paths (sample/OB HDF5 and TIFF paths)
- Processing timestamp
- Software version
- ROI applied (if any)

### Resonance mode: a spectrum instead of images

Passing `spectrum_roi` replaces the output above with a **1-D transmission spectrum** — one point per
TOF bin, the sample's mean counts over the region divided by the open beam's mean counts over the same
region — written as a three-column ASCII file plus an HDF5 sibling:

| Output | Dimensions | Description |
|--------|------------|-------------|
| `bin_index,transmission,uncertainty` ASCII | (N_bins,) | comma-delimited, one plain header line |
| Transmission | (TOF,) | dimensionless, in the HDF5 sibling |
| Uncertainty | (TOF,) | propagated 1σ |
| tof coordinate | (N_bins + 1,) | bin edges, so the spectrum can be rebinned again |
| spectra_tof | (N_bins,) | each bin's representative time |

Everything before the normalization is unchanged, so a spectrum run and an image run of the same data
see the same counts. Frame-index binning applies as it does here. TIFF output is refused for a spectrum.
See {doc}`../resonance_mode` for the format, the coordinate-frame caveat and worked examples.

---

## 4. Coordinate Conversions

TOF can be converted to energy or wavelength using the flight path length and the
detector time offset (`detector_time_offset` from metadata, issue #141):

```
TOF → Wavelength:
  λ = (h × (TOF + offset)) / (m_n × L)

TOF → Energy:
  E = (1/2) × m_n × (L / (TOF + offset))²

where:
  h = Planck's constant
  m_n = neutron mass
  L = source-to-detector distance
  offset = detector time offset
```

---

## 5. Decision Points

| Step | Decision | Options |
|------|----------|---------|
| 1 | ROI needed? | Crop each frame as it loads, or full frame |
| 2 | Multiple runs? | Combine or single run |
| 4 | Statistics adequate? | Yes → proceed / No → recommend rebinning |
| 5 | Rebinning type | TOF (combine N bins) / Spatial (NxN) / None |
| 8 | Air region correction? | Apply if p_charge insufficient / Skip |

---

## 6. Rebinning Constraints

TPX1 histogram data has fixed TOF bins determined at acquisition. Rebinning options:

**TOF Rebinning** (`rebin_tof`, `unit` selects the mode) — sum-only, edge-snapping:
- `bins` (default): combine N adjacent bins; new edges = `original_edges[::N]`,
  with the final original edge appended if `[::N]` did not already include it
- `manual` / `time` / `wavelength`: request edges by explicit list, time width, or
  wavelength width — requested edges are **snapped to the nearest original edge**
  (bins are never split), so the result still only combines adjacent original bins

**Flexible bin-list rebinning** (`rebin_by_tof=[[start, stop], ...]` with `rebin_reduction`):
- Group frames into arbitrary, variable-width bins via an explicit list of **half-open**
  frame-index ranges (Python convention: `[0, 4]` = frames 0–3). Combine each bin by
  `rebin_reduction` — `"mean"` (default for a list), `"sum"`, or `"median"` — instead of the
  sum-only adjacent-bin summing. Variances propagate accordingly (mean `ΣVar/N²`, sum `ΣVar`); the
  median value is exact, and for bins of 3+ frames its uncertainty uses NeuNorm's standard
  median-variance approximation `Var(median) ≈ (π / (2n)) · mean(Var)`, logged with a warning that it
  is an estimate. Bins of 1–2 frames use the exact `Var(mean)` (the median equals the mean there).
  This is the same approximation NeuNorm applies in `reference_preparer.median_with_variance` and the
  gamma filter, so median uncertainties are consistent package-wide. Computing an exact small-sample
  median variance would require per-pixel resampling (bootstrap) — sound in theory, but not tractable
  for detector-scale stacks, so the approximation is the deliberate production choice.
- **You get exactly one image per requested range.** Frames covered by no range are **dropped
  silently** — this is a deliberate, requested design choice, not an oversight. Because ranges are
  half-open, `[[0, 4], [5, 30]]` covers frames 0–3 and 5–29, so frame 4 is dropped; write
  `[[0, 5], [5, 30]]` if you meant the two ranges to be contiguous. The same applies before the first
  and after the last range. Nothing is masked or logged; check the per-bin `spectra_tof` values
  (below) to see which frames each output image actually covers. Skipping frames *within* a range is
  impossible by construction; overlapping, out-of-bounds, or unordered lists are rejected with a
  clear error.

> ⚠️ **Dropping frames is supported, but the result is not a physical spectrum — prefer contiguous
> ranges.** This is delivered as requested; the two consequences below are inherent to it, not bugs.
>
> **1. The time axis cannot be exact.** scipp stores a binned axis as `N + 1` edges for `N` images,
> so neighbouring images *share* a boundary number that means both "image *i* ends" and
> "image *i+1* begins". That is only true if the images tile time continuously. Once a frame is
> dropped those are two different times and the format has one number for both. NeuNorm keeps the
> **leading** edges exact (matching the `*_Spectra.txt` convention), so the omitted span is absorbed
> into the closing edge of the bin before it. With 0.1 s frames, `[[0, 1], [3, 5]]` labels image 0 as
> spanning 0.1–0.4 s although it contains only frame 0 (0.1–0.2 s) — about a **67 % error in that
> image's reported wavelength band centre**, since `wavelength`/`energy` are derived from these edges.
>
> **2. The output images no longer cover adjacent bands.** Bragg-edge fitting, resonance analysis and
> integrating over a wavelength range all assume a continuous, gap-free axis. After dropping frames
> the bands do not abut and one width is overstated, so those analyses are no longer valid on that
> axis. Use frame dropping to exclude known-bad frames from data you inspect image by image; use
> contiguous ranges when the stack will be analysed as a spectrum.
>
> **Always exact, with or without dropping:** every pixel value and variance, every bin's leading
> edge, and `spectra_tof` — the per-image time that tells you what each image really contains.
- **TIFF output shape**: by default the whole stack is written as one multi-page scitiff file whose
  channels are intensities, standard deviations and the mask. Pass `tiff_one_file_per_image=True` to
  write **one scitiff per image** instead (`<stem>_00000.tiff`, `<stem>_00001.tiff`, … in TOF order —
  one normalization per file), which suits ImageJ workflows that open individual images. Those files
  are **single-page**: they contain only the normalization, so a viewer shows exactly as many images
  as you have TOF bins rather than three times that many. The trade-off is that scitiff stores
  variances only in the stdev channel, so a per-image file carries **no uncertainty** — take that from
  the HDF5 output. Each file still carries its own bin's `tof` bounds, `spectra_tof` time, masks and
  metadata. HDF5 output is unaffected.
- Each output bin carries a `spectra_tof` coordinate = the mean of its member frames' times,
  written to the output file. `neunorm.tof.histogram_rebinner.linear_bin_list` / `log_bin_list`
  generate uniform / geometric frame-index bin lists to pass as `rebin_tof`'s `width`.

**Spatial Rebinning**:
- Combine NxN pixel blocks, over the same good pixels in sample and open beam
- Reduces spatial resolution
- Preserves TOF resolution

**Cannot do**:
- Split an existing bin or place an edge inside one (sub-original-bin resolution)
  — requested edges that fall mid-bin are snapped to the nearest original edge
- Heterogeneous (variable-width) bins and mean/median reduction ARE available via the flexible
  bin-list path above, but still only on whole original frames; finer-than-acquisition binning
  requires event-mode data (TPX3)

---

## 7. Development Components

### Required Modules

| Component | Purpose | Priority |
|-----------|---------|----------|
| `loaders.tiff_loader` | Load TIFF histogram stacks | P0 |
| `loaders.tiff_loader` (`roi=`) | Crop each frame to the ROI as it loads | P1 |
| `loaders.metadata_loader` | Extract p_charge, shutter_counts, TOF edges | P0 |
| `processing.run_combiner` | Aggregate multiple runs | P0 |
| `tof.pixel_detector` | Identify dead pixels | P0 |
| `tof.statistics_analyzer` | Analyze bin occupancy, compute SNR | P0 |
| `tof.histogram_rebinner` | Combine adjacent TOF bins | P0 |
| `processing.spatial_rebinner` | Combine NxN pixel blocks | P1 |
| `processing.normalizer` | Apply p_charge correction | P0 |
| `processing.normalizer` | Compute transmission | P0 |
| `processing.air_region_corrector` | Optional post-normalization correction | P1 |
| `processing.uncertainty_calculator` | Error propagation | P0 |
| `tof.coordinate_converter` | TOF ↔ λ ↔ E | P1 |
| `exporters.hdf5_writer` / `exporters.tiff_writer` | Write results (HDF5 primary; TIFF optional) | P0 |

### Data Models

```
InputData:
  - sample: NDArray[float32]         # (N, TOF, y, x) or (TOF, y, x)
  - open_beam: NDArray[float32]      # (TOF, y, x)
  - tof_edges: NDArray[float64]      # (N_bins + 1,)
  - p_charge_sample: float32
  - p_charge_OB: float32
  - flight_path_length: float32      # meters
  - roi: Optional[Tuple[int, int, int, int]]
  - metadata: Dict

RebinConfig:
  - tof_factor: Optional[int]        # combine N adjacent TOF bins
  - spatial_factor: Optional[int]    # combine NxN pixels

ProcessedData:
  - transmission: NDArray[float32]   # (TOF, y, x)
  - uncertainty: NDArray[float32]    # (TOF, y, x)
  - tof_edges: NDArray[float64]      # (N_bins + 1,) - updated if rebinned
  - dead_pixel_mask: NDArray[bool]   # (y, x)
  - metadata: Dict
```

---

## 8. Validation Criteria

- [ ] Transmission values in expected range per TOF bin
- [ ] inf/nan only at zero-denominator (OB) pixels; masks are preserved, not value-filled
- [ ] Uncertainty > 0 for all valid pixels and TOF bins
- [ ] Dead pixel mask correctly identifies zero-count pixels
- [ ] TOF bin edges monotonically increasing
- [ ] Rebinning preserves total counts
- [ ] Beam correction factor close to 1.0
