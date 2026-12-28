# VENUS TPX3 Data Reduction Workflow

**Beamline**: VENUS (SNS)
**Detector**: Timepix3 (TPX3)
**Beam Type**: Pulsed with TOF
**Applications**: Bragg edge imaging, resonance imaging, hyperspectral nCT, nGI

---

## Data Modes

TPX3 supports two operational modes with different input data:

| Mode | Input | Source | Binning Flexibility |
|------|-------|--------|---------------------|
| **Event Mode** | HDF5 event files | Raw detector output | Full (arbitrary bin schemes) |
| **Histogram Mode** | TIFF stacks | DAQ pipeline pre-binned | Limited (combine adjacent bins) |

---

## Part A: Event Mode Workflow

**Data Mode**: Event (raw neutron events with timing)

### A.1 Pipeline Flowchart

> **⚠️ Design sketch — not the current API.** The Pulse Reconstruction stage shown below (and "Load Pulse Timestamps") reflects an earlier/intended design. The shipped event pipeline (`run_venus_tpx3_event_pipeline`) loads NeXus `event_time_offset` (already relative TOF), converts it to ns, and histograms directly via `convert_events_to_histogram` — it does **not** load pulse timestamps or reconstruct pulse IDs. Treat the code as authoritative.

```mermaid
flowchart TD
    subgraph Input["1. Event Loading"]
        A1[HDF5 Events] --> A[Load Sample Events]
        A2[HDF5 Events] --> B[Load OB Events]
        A3[DAQ] --> C[Load Pulse Timestamps]
        A4[DAQ] --> M[Load p_charge]
    end

    subgraph PulseRecon["2. Pulse Reconstruction"]
        PR1[Assign Events to Pulses]
        PR2[Calculate Relative TOF]
        PR3[Handle Rollover]
    end

    subgraph EventConv["3. Event → Histogram"]
        EC[Bin by TOF,y,x]
        EH[3D Histogram Native Resolution]
    end

    subgraph RunCombine["4. Run Combining"]
        RC1{Multiple Runs?}
        RC2[Average Histograms + p_charge]
        RC3[Single Run]
    end

    subgraph ROI["5. ROI Clipping"]
        D{ROI Specified?}
        E[Apply Spatial ROI]
        F[Full Frame]
    end

    subgraph PixelDetect["6-7. Pixel Detection"]
        PD1[Dead Pixel Detection]
        PD2[Hot Pixel Detection]
        PM1[Dead Mask]
        PM2[Hot Mask]
        PM3[Combined Mask]
    end

    subgraph Stats["8. Statistics Analysis"]
        ST1[Count per TOF Bin]
        ST2[SNR Analysis]
        ST3[Binning Recommendation]
    end

    subgraph Coarsen["9. Adaptive Coarsening"]
        CO1{Stats OK?}
        CO2[Spatial/TOF Coarsening]
        CO4[Proceed]
    end

    subgraph Binning["10. Apply Binning"]
        BN1{Binning Type?}
        BN2[Uniform]
        BN3[Heterogeneous]
        BN4[Keep Native]
    end

    subgraph BeamCorr["11. Beam Correction"]
        BC["f = p_charge_OB / p_charge_Sample"]
    end

    subgraph Norm["12. Normalization"]
        N["T(TOF) = Sample(TOF) / OB(TOF) × f"]
    end

    subgraph AirCorr["13. Air Region Correction (Optional)"]
        AC1{Air ROI?}
        AC2["T_final = T / mean(T_air)"]
        AC3[Skip]
    end

    subgraph UQ["14. Experiment Error"]
        UQ1[Poisson + p_charge σ]
        UQ2[Error Propagation]
    end

    subgraph Output["15. Output"]
        O1[Transmission 3D]
        O2[Uncertainty 3D]
        O3[TOF Bin Edges]
        O4[Dead Pixel Mask]
        O5[Hot Pixel Mask]
        O6[Metadata]
    end

    Input --> PR1
    PR1 --> PR2
    PR2 --> PR3
    PR3 --> EC
    EC --> EH
    EH --> RC1
    RC1 -->|Yes| RC2
    RC1 -->|No| RC3
    RC2 --> D
    RC3 --> D
    D -->|Yes| E
    D -->|No| F
    E --> PD1
    F --> PD1
    PD1 --> PM1
    PD1 --> PD2
    PD2 --> PM2
    PM1 --> PM3
    PM2 --> PM3
    PM3 --> ST1
    ST1 --> ST2
    ST2 --> ST3
    ST3 --> CO1
    CO1 -->|No| CO2
    CO1 -->|Yes| CO4
    CO2 --> BN1
    CO4 --> BN1
    BN1 -->|Uniform| BN2
    BN1 -->|Hetero| BN3
    BN1 -->|None| BN4
    BN2 --> BC
    BN3 --> BC
    BN4 --> BC
    BC --> N
    N --> AC1
    AC1 -->|Yes| AC2
    AC1 -->|No| AC3
    AC2 --> UQ1
    AC3 --> UQ1
    UQ1 --> UQ2
    UQ2 --> O1
    UQ2 --> O2
    UQ2 --> O3
    PM1 --> O4
    PM2 --> O5
    O1 --> O6
    O2 --> O6
    O3 --> O6
    O4 --> O6
    O5 --> O6

    style Input fill:#e1f5ff
    style PulseRecon fill:#ffe1f5
    style EventConv fill:#ffe1f5
    style RunCombine fill:#f5e1ff
    style ROI fill:#fff4e1
    style PixelDetect fill:#ffe1e1
    style Stats fill:#e1f5ff
    style Coarsen fill:#fff4e1
    style Binning fill:#ffe1f5
    style BeamCorr fill:#e1f5ff
    style Norm fill:#e1ffe1
    style AirCorr fill:#fff4e1
    style UQ fill:#ffe1cc
    style Output fill:#f5e1ff
```

---

### A.2 Inputs

| Input | Format | Required | Description |
|-------|--------|----------|-------------|
| Sample events | HDF5 event files | Yes | Raw events (x, y, TOA, ToT) |
| Open Beam events | HDF5 event files | Yes | Reference events without sample |
| Pulse timestamps | From DAQ | Yes | T0 trigger times for pulse ID reconstruction |
| ROI | (x0, y0, x1, y1) | No | Spatial region of interest |

**Metadata** (from files or DAQ):
- Acquisition time
- p_charge (proton charge - beam intensity proxy)
- Source-to-detector distance (L)
- Pulse frequency (60 Hz at SNS)

**Key Characteristics**:
- No dark current correction (counting detector)
- Event data requires pulse reconstruction and histogramming
- Hot pixel detection required (radiation damage)
- Full hyperspectral capability with flexible rebinning
- Most complex pipeline due to event processing

**A pixel that fails only during the sample run is not masked.** Dead and hot pixels are read from the
open beam. A pixel that loses counts only in the sample run looks like absorption, and one that gains
counts only there looks too transparent. An open beam taken after the sample shows such a pixel.

---

### A.3 Event Data Structure

TPX3 records individual neutron events with:

| Field | Description |
|-------|-------------|
| x, y | Pixel coordinates |
| TOA | Time of Arrival (absolute timestamp, 1.5625 ns resolution) |
| ToT | Time over Threshold (energy proxy) |

**Challenge**: TOA is absolute time, not relative to neutron pulse. Must reconstruct which pulse each event belongs to (pulse ID reconstruction).

---

### A.4 Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Load Event Data                                        │
│  ───────────────────────                                        │
│  • Load Sample event files → event arrays (x, y, TOA, ToT)      │
│  • Load OB event files → event arrays                           │
│  • Load pulse timestamps from DAQ (T0 triggers)                 │
│  • Load metadata: p_charge, acquisition time                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Pulse ID Reconstruction                                │
│  ───────────────────────────────                                │
│  CRITICAL: Assign each event to correct neutron pulse           │
│                                                                 │
│  FOR each event:                                                │
│    • Find nearest preceding pulse timestamp                     │
│    • Calculate relative TOF = TOA - pulse_timestamp             │
│    • Handle rollover (TOA counter wraps at ~107 seconds)        │
│    • Assign pulse_id                                            │
│                                                                 │
│  Rollover correction:                                           │
│    • TOA counter: 48-bit, 1.5625 ns resolution                  │
│    • Max time before rollover: ~107 seconds                     │
│    • Detect discontinuities, apply correction                   │
│                                                                 │
│  Output: events with (x, y, relative_TOF, ToT, pulse_id)        │
│                                                                 │
│  Note: This step is computationally intensive (JIT compilation) │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: Event-to-Histogram Conversion                          │
│  ─────────────────────────────────────                          │
│  Convert events to 3D histogram at NATIVE resolution:           │
│                                                                 │
│  • Define TOF bins at native resolution (fine binning)          │
│  • Bin events by (TOF, y, x)                                    │
│  • Sample_hist = histogram3d(sample_events)                     │
│  • OB_hist = histogram3d(ob_events)                             │
│                                                                 │
│  Output: 3D histograms (TOF_native, y, x)                       │
│                                                                 │
│  Note: Keep native resolution here; rebinning comes later       │
│  This allows flexible rebinning without reprocessing events     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: Run Combining (Critical for VENUS)                     │
│  ──────────────────────────────────────────                     │
│  IF multiple runs provided:                                     │
│    • Average histograms across runs (sample, OB separately)     │
│    • Average p_charge across runs (normalize_by_runs=True)      │
│    • Average acquisition time (duration) across runs            │
│    • Bad pixels detected once, post-combine                     │
│                                                                 │
│  Important: Combine AFTER histogramming, not at event level     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: ROI Clipping (Optional)                                │
│  ───────────────────────────────                                │
│  IF ROI specified:                                              │
│    • Crop spatial dimensions: arr[:, y0:y1, x0:x1]              │
│    • TOF dimension unchanged                                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: Dead Pixel Detection                                   │
│  ────────────────────────────                                   │
│  • Sum OB across TOF: OB_summed = sum(OB_hist, axis=TOF)        │
│  • dead_mask = (OB_summed == 0)                                 │
│  • Output: 2D boolean mask (y, x)                               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: Hot Pixel Detection                                    │
│  ───────────────────────────                                    │
│  TPX3-specific: radiation damage causes false counts            │
│                                                                 │
│  Detection methods:                                             │
│    a) Statistical: anomalously high count rate                  │
│       hot_mask = (OB_summed > median + k×σ)                     │
│                                                                 │
│    b) ToT-based: filter events with abnormal ToT values         │
│       (can be applied at event level before histogramming)      │
│                                                                 │
│    c) Temporal: inconsistent counts across TOF bins             │
│       (hot pixels often show uniform counts vs TOF)             │
│                                                                 │
│  Output: 2D boolean hot_pixel_mask (y, x)                       │
│                                                                 │
│  Combined: bad_pixels = dead_mask | hot_mask                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8: Statistics Analysis & Binning Recommendation           │
│  ────────────────────────────────────────────────────           │
│  Analyze count statistics per TOF bin:                          │
│                                                                 │
│  FOR each TOF bin t:                                            │
│    • N_counts[t] = sum(OB_hist[t, :, :]) excluding bad_pixels   │
│    • SNR[t] = √(N_counts[t])                                    │
│                                                                 │
│  Generate recommendation:                                       │
│    • Identify bins with inadequate statistics                   │
│    • Recommend rebinning strategy:                              │
│      a) Uniform (combine N adjacent bins)                       │
│      b) Heterogeneous (variable width)                          │
│      c) None (sufficient statistics)                            │
│                                                                 │
│  Feature preservation:                                          │
│    • Detect Bragg edges, resonances                             │
│    • Keep fine binning around features                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 9: Adaptive Coarsening (Conditional)                      │
│  ─────────────────────────────────────────                      │
│  IF statistics inadequate AND user accepts coarsening:          │
│                                                                 │
│  Option A: Spatial binning                                      │
│    • Bin NxN spatial pixels                                     │
│    • Sample and OB sum the same good pixels of a block          │
│    • A block is masked only when no good pixel is left          │
│    • Trade-off: lose spatial resolution                         │
│                                                                 │
│  Option B: TOF rebinning                                        │
│    • Combine adjacent TOF bins                                  │
│    • Trade-off: lose energy resolution                          │
│                                                                 │
│  Option C: Augmentation (future plugin)                         │
│    • ML-based denoising                                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 10: Apply Binning                                         │
│  ─────────────────────                                          │
│  IF rebinning requested:                                        │
│                                                                 │
│  Uniform:                                                       │
│    • new_edges = tof_edges[::bin_factor]                        │
│    • data_binned = sum over bin_factor bins                     │
│                                                                 │
│  Heterogeneous:                                                 │
│    • User provides custom bin edges                             │
│    • Aggregate counts within each new bin                       │
│                                                                 │
│  Output: rebinned histograms + new TOF edges                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 11: Beam Correction                                       │
│  ────────────────────────                                       │
│  PRIMARY correction - p_charge-based:                           │
│                                                                 │
│    f_beam = p_charge_OB / p_charge_sample                       │
│                                                                 │
│  Applied uniformly across all TOF bins                          │
│                                                                 │
│  Note: Unlike TPX1, no shutter_counts for event-mode TPX3       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 12: Normalization                                         │
│  ──────────────────────                                         │
│  FOR each TOF bin t:                                            │
│                                                                 │
│    T[t,x,y] = (Sample_hist[t,x,y] / OB_hist[t,x,y]) × f         │
│                                                                 │
│                                                                 │
│  Handle division:                                               │
│    • bad_pixels carried as a scipp mask (not NaN-filled)        │
│    • OB == 0 yields inf/nan as a division artifact              │
│                                                                 │
│  Formula:                                                       │
│    T(TOF) = [I_sample(TOF) / I_OB(TOF)] × f_p_charge            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 13: Air Region Correction (Optional)                      │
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
│  Note: Can apply per-TOF or globally (user choice)              │
│  Goal: Correct residual fluctuations not captured by p_charge   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 14: Experiment Error Propagation                          │
│  ─────────────────────────────────────                          │
│  Sources:                                                       │
│    • Poisson: σ_N = √(N) for counts                             │
│    • p_charge: σ_p (Gaussian)                                   │
│    • Air region: σ_air (if air correction applied)              │
│                                                                 │
│  Per TOF bin:                                                   │
│                                                                 │
│    σ_T(TOF) = T(TOF) × √[ 1/N_sample(TOF) + 1/N_OB(TOF) +       │
│                           (σ_p_sample/p_sample)² +              │
│                           (σ_p_OB/p_OB)² ]                      │
│                                                                 │
│  If air correction: add (σ_air/<T_air>)² term                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 15: Output                                                │
│  ────────────                                                   │
│  • Transmission: 3D array (TOF, x, y)                           │
│  • Experiment Error: 3D array (same shape)                      │
│  • TOF Bin Edges: 1D array (N_bins + 1)                         │
│  • Dead Pixel Mask: 2D boolean (x, y)                           │
│  • Hot Pixel Mask: 2D boolean (x, y)                            │
│  • Metadata: provenance dict (paths, timestamp, version, ROI)   │
└─────────────────────────────────────────────────────────────────┘
```

---

### A.5 Output Specification

| Output | Dimensions | dtype | Description |
|--------|------------|-------|-------------|
| Transmission | (TOF, x, y) | float32 | TOF-resolved transmission |
| Experiment Error | (TOF, x, y) | float32 | Propagated uncertainty (1σ) |
| TOF Bin Edges | (N_bins+1,) | float64 | Time-of-flight boundaries (ns) |
| Dead Pixel Mask | (x, y) | bool | True = dead pixel |
| Hot Pixel Mask | (x, y) | bool | True = hot pixel |
| Metadata | dict | - | Processing provenance |

**Metadata contents**:
- Input file paths (sample and OB)
- Processing timestamp
- ROI applied (if any)
- Software version

#### Resonance mode: a spectrum instead of images

Both TPX3 modes accept `spectrum_roi`, which replaces the output above with a **1-D transmission
spectrum** — one point per TOF bin, the sample's mean counts over the region divided by the open beam's
mean counts over the same region — written as a three-column
`bin_index,transmission,uncertainty` ASCII file plus an HDF5 sibling carrying the `N+1` `tof` bin edges,
the per-bin `spectra_tof` time and the provenance. Everything before the normalization is unchanged, so
a spectrum run and an image run of the same data see the same counts; frame-index binning applies as it
does here, and TIFF output is refused for a spectrum. See {doc}`../resonance_mode`.

---

### A.6 Pulse ID Reconstruction Detail

> **⚠️ Design sketch — not the current API.** This section describes an earlier/intended design; the shipped implementation differs (see the referenced `src/neunorm/...` modules). Treat the code as authoritative.

This is the most critical and complex step for TPX3 event data:

```
Input:
  - events: array of (x, y, TOA, ToT)
  - pulse_timestamps: array of T0 trigger times from DAQ

Algorithm:
  1. Sort events by TOA
  2. Sort pulse_timestamps
  3. For each event:
     a. Binary search to find preceding pulse
     b. relative_TOF = event_TOA - pulse_timestamp
     c. Handle edge cases:
        - Event before first pulse: discard or assign to first
        - Event far after pulse (> 1/60 Hz): likely rollover
     d. Rollover detection:
        - If TOA suddenly decreases by ~107 seconds
        - Add rollover offset

Output:
  - events with pulse_id and relative_TOF

Performance:
  - O(N log M) where N=events, M=pulses
  - Implemented with Numba JIT for performance
```

---

### A.7 Decision Points

| Step | Decision | Options |
|------|----------|---------|
| 2 | Rollover handling | Automatic / Manual offset |
| 4 | Multiple runs? | Combine or single run |
| 5 | ROI needed? | Apply crop or full frame |
| 7 | Hot pixel method | Statistical / ToT / Temporal |
| 8 | Statistics adequate? | Proceed / Recommend coarsening |
| 9 | Coarsening type | Spatial / TOF / Augmentation / None |
| 10 | Binning type | Uniform / Heterogeneous / Keep native |

---

### A.8 Development Components

### Required Modules

| Component | Purpose | Priority |
|-----------|---------|----------|
| `loaders.event_loader` | Load TPX3 HDF5 event files | P0 |
| `tof.pulse_reconstruction` | Assign events to pulses | P0 |
| `tof.event_converter` | Events → 3D histogram | P0 |
| `processing.run_combiner` | Aggregate multiple runs | P0 |
| `processing.roi_clipper` | Apply ROI | P1 |
| `tof.pixel_detector` | Identify dead pixels | P0 |
| `tof.pixel_detector` | Identify hot pixels | P0 |
| `tof.statistics_analyzer` | Analyze bin occupancy | P0 |
| `tof.statistics_analyzer` | Recommend rebinning | P0 |
| `tof.histogram_rebinner` | Apply rebinning | P0 |
| `processing.normalizer` | Apply p_charge correction | P0 |
| `processing.normalizer` | Compute transmission | P0 |
| `processing.uncertainty_calculator` | Error propagation | P0 |
| `tof.coordinate_converter` | TOF ↔ λ ↔ E | P1 |
| `exporters.hdf5_writer` / `exporters.tiff_writer` | Write results (HDF5 primary; TIFF optional) | P0 |

### Data Models

```
EventData:
  - x: NDArray[uint16]          # pixel x
  - y: NDArray[uint16]          # pixel y
  - toa: NDArray[uint64]        # Time of Arrival (raw)
  - tot: NDArray[uint16]        # Time over Threshold
  - n_events: int

ProcessedEvents:
  - x: NDArray[uint16]
  - y: NDArray[uint16]
  - relative_tof: NDArray[float64]  # relative to pulse
  - tot: NDArray[uint16]
  - pulse_id: NDArray[int32]

InputData:
  - sample_events: List[EventData]  # per rotation
  - ob_events: EventData
  - pulse_timestamps: NDArray[float64]
  - p_charge_sample: float32
  - p_charge_OB: float32
  - flight_path_length: float32
  - roi: Optional[Tuple[int, int, int, int]]
  - metadata: Dict

BinningConfig:
  - method: Literal["uniform", "heterogeneous", "none"]
  - bin_factor: Optional[int]
  - custom_edges: Optional[NDArray]
  - preserve_features: bool

ProcessedData:
  - transmission: NDArray[float32]   # (N, TOF, y, x)
  - uncertainty: NDArray[float32]    # (N, TOF, y, x)
  - tof_edges: NDArray[float64]      # (N_bins + 1,)
  - dead_pixel_mask: NDArray[bool]   # (y, x)
  - hot_pixel_mask: NDArray[bool]    # (y, x)
  - metadata: Dict
```

---

### A.9 Key Differences from VENUS TPX1 (Event Mode)

| Aspect | TPX1 | TPX3 |
|--------|------|------|
| Input format | Histogram (pre-binned) | Events (raw) |
| Pulse reconstruction | Not needed | Required |
| Hot pixels | Not applicable | Required detection |
| Initial binning | Fixed by detector | Flexible (native) |
| Beam correction | p_charge or shutter | p_charge only |
| Complexity | Medium | High |
| Performance | Fast | Event processing intensive |

---

### A.10 Validation Criteria

- [ ] Pulse reconstruction assigns all events correctly
- [ ] No event assigned to wrong pulse (check TOF range)
- [ ] Event-to-histogram preserves total event count
- [ ] Transmission values in expected range per TOF bin
- [ ] No NaN except where bad_pixels=True
- [ ] Uncertainty > 0 for all valid pixels
- [ ] Hot pixel mask identifies anomalous pixels
- [ ] Dead pixel mask identifies zero-count pixels
- [ ] TOF bin edges monotonically increasing
- [ ] Rebinning preserves total counts
- [ ] Beam correction factor reasonable

---

## Part B: Histogram Mode Workflow

**Data Mode**: Histogram (DAQ pipeline pre-binned from events)

In histogram mode, the DAQ pipeline converts raw TPX3 events to histograms with pre-defined TOF bins before NeuNorm processing. The input is TIFF stacks similar to TPX1, but the histograms originate from TPX3 event data.

### B.1 Pipeline Flowchart

```mermaid
flowchart TD
    subgraph Input["1. Data Loading"]
        A1[TIFF Stack] --> A[Load Sample Histograms]
        A2[TIFF Stack] --> B[Load OB Histograms]
        A3[Metadata] --> C[Load TOF Bin Edges]
        A4[DAQ] --> M[Load p_charge]
        subgraph ROI["ROI Crop, Each Frame As It Is Read"]
            D{ROI Specified?}
            E[Keep ROI of Each Frame]
            F[Full Frame]
        end
    end

    subgraph RunCombine["2. Run Combining"]
        RC1{Multiple Runs?}
        RC2[Average Histograms + p_charge]
        RC3[Single Run]
    end

    subgraph PixelDetect["3-4. Pixel Detection"]
        PD1[Dead Pixel Detection]
        PD2[Hot Pixel Detection]
        PM1[Dead Mask]
        PM2[Hot Mask]
        PM3[Combined Mask]
    end

    subgraph Stats["5. Statistics Analysis"]
        ST1[Count per TOF Bin]
        ST2[SNR Analysis]
        ST3[Rebinning Recommendation]
    end

    subgraph Rebin["6. Rebinning"]
        RB1{Rebinning?}
        RB2[Combine N Adjacent Bins]
        RB3[Keep Original]
    end

    subgraph BeamCorr["7. Beam Correction"]
        BC["f = p_charge_OB / p_charge_Sample"]
    end

    subgraph Norm["8. Normalization"]
        N["T(TOF) = Sample(TOF) / OB(TOF) × f"]
    end

    subgraph AirCorr["9. Air Region Correction (Optional)"]
        AC1{Air ROI?}
        AC2["T_final = T / mean(T_air)"]
        AC3[Skip]
    end

    subgraph UQ["10. Experiment Error"]
        UQ1[Poisson + p_charge σ]
        UQ2[Error Propagation]
    end

    subgraph Output["11. Output"]
        O1[Transmission 3D]
        O2[Uncertainty 3D]
        O3[TOF Bin Edges]
        O4[Dead Pixel Mask]
        O5[Hot Pixel Mask]
        O6[Metadata]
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
    RC2 --> PD1
    RC3 --> PD1
    PD1 --> PM1
    PD1 --> PD2
    PD2 --> PM2
    PM1 --> PM3
    PM2 --> PM3
    PM3 --> ST1
    ST1 --> ST2
    ST2 --> ST3
    ST3 --> RB1
    RB1 -->|Yes| RB2
    RB1 -->|No| RB3
    RB2 --> BC
    RB3 --> BC
    BC --> N
    N --> AC1
    AC1 -->|Yes| AC2
    AC1 -->|No| AC3
    AC2 --> UQ1
    AC3 --> UQ1
    UQ1 --> UQ2
    UQ2 --> O1
    UQ2 --> O2
    UQ2 --> O3
    PM1 --> O4
    PM2 --> O5
    O1 --> O6
    O2 --> O6
    O3 --> O6
    O4 --> O6
    O5 --> O6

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

### B.2 Inputs

| Input | Format | Required | Description |
|-------|--------|----------|-------------|
| Sample histograms | TIFF stack | Yes | Pre-binned TOF histograms (TOF, y, x) |
| Open Beam histograms | TIFF stack | Yes | Reference histograms without sample |
| TOF bin edges | Metadata/file | Yes | Time-of-flight bin boundaries |
| ROI | (x0, y0, x1, y1) | No | Spatial region of interest. Each frame is cropped as it is read, before runs are combined, so memory scales with the ROI rather than the detector. |

**Metadata** (from files or DAQ):
- Acquisition time
- p_charge (proton charge)
- Source-to-detector distance (L)
- TOF bin configuration

**Key Differences from Event Mode**:
- No pulse reconstruction (handled by DAQ)
- Input is pre-binned histograms (TIFF), not raw events
- Rebinning limited to combining adjacent bins
- Hot pixel detection still required (TPX3 characteristic)

As in event mode, dead and hot pixels are read from the open beam. A pixel that fails only during the
sample run is not masked: it looks like absorption if it loses counts, and too transparent if it gains them.

---

### B.3 Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: Load Histogram Data                                    │
│  ───────────────────────────                                    │
│  • Load Sample TIFF stack → 3D array (TOF, y, x)                │
│  • Load OB TIFF stack → 3D array (TOF, y, x)                    │
│  • Load TOF bin edges from metadata                             │
│  • Load metadata: p_charge, acquisition time                    │
│  • Validate uncropped frame sizes as each family loads:         │
│    runs of a family must match its first run's (TOF, y, x);     │
│    OB (y, x) must match the sample's                            │
│  IF ROI specified, as each frame is read:                       │
│    • Keep only the ROI: frame[y0:y1, x0:x1]                     │
│    • Only the ROI is stored; memory scales with the ROI         │
│                                                                 │
│  Note: DAQ pipeline has already converted events to histograms  │
│  with pre-defined TOF bins                                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: Run Combining (Critical for VENUS)                     │
│  ──────────────────────────────────────────                     │
│  IF multiple runs provided:                                     │
│    • Average histograms across runs (sample, OB separately)     │
│    • Average p_charge across runs (normalize_by_runs=True)      │
│    • Average acquisition time (duration) across runs            │
│    • Bad pixels detected once, post-combine                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: Dead Pixel Detection                                   │
│  ────────────────────────────                                   │
│  • Sum OB across TOF: OB_summed = sum(OB_hist, axis=TOF)        │
│  • dead_mask = (OB_summed == 0)                                 │
│  • Output: 2D boolean mask (y, x)                               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: Hot Pixel Detection                                    │
│  ───────────────────────────                                    │
│  TPX3-specific: radiation damage causes false counts            │
│  (applies to histogram mode since source is TPX3)               │
│                                                                 │
│  Detection methods:                                             │
│    a) Statistical: anomalously high count rate                  │
│       hot_mask = (OB_summed > median + k×σ)                     │
│                                                                 │
│    b) Temporal: inconsistent counts across TOF bins             │
│       (hot pixels often show uniform counts vs TOF)             │
│                                                                 │
│  Output: 2D boolean hot_pixel_mask (y, x)                       │
│                                                                 │
│  Combined: bad_pixels = dead_mask | hot_mask                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: Statistics Analysis & Rebinning Recommendation         │
│  ──────────────────────────────────────────────────────         │
│  Analyze count statistics per TOF bin:                          │
│                                                                 │
│  FOR each TOF bin t:                                            │
│    • N_counts[t] = sum(OB_hist[t, :, :]) excluding bad_pixels   │
│    • SNR[t] = √(N_counts[t])                                    │
│                                                                 │
│  Generate recommendation:                                       │
│    • Identify bins with inadequate statistics                   │
│    • Recommend rebinning factor (combine N adjacent bins)       │
│    • Note features (Bragg edges) to preserve                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: Rebinning (Optional)                                   │
│  ─────────────────────────────                                  │
│  IF rebinning requested:                                        │
│                                                                 │
│  Combine N adjacent TOF bins:                                   │
│    • new_edges = tof_edges[::N]                                 │
│    • data_rebinned = sum over groups of N bins                  │
│                                                                 │
│  Spatial rebinning (if needed):                                 │
│    • Bin MxM spatial pixels                                     │
│    • Sample and OB sum the same good pixels of a block          │
│    • A block is masked only when no good pixel is left          │
│    • Trade-off: lose spatial resolution                         │
│                                                                 │
│  CONSTRAINT: Cannot create arbitrary bin schemes                │
│  (events already binned by DAQ - can only combine existing)     │
│                                                                 │
│  Output: rebinned histograms + new TOF edges                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: Beam Correction                                        │
│  ────────────────────────                                       │
│  PRIMARY correction - p_charge-based:                           │
│                                                                 │
│    f_beam = p_charge_OB / p_charge_sample                       │
│                                                                 │
│  Applied uniformly across all TOF bins                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8: Normalization                                          │
│  ──────────────────────                                         │
│  FOR each TOF bin t:                                            │
│                                                                 │
│    T[t,y,x] = (Sample_hist[t,y,x] / OB_hist[t,y,x]) × f         │
│                                                                 │
│                                                                 │
│  Handle division:                                               │
│    • bad_pixels carried as a scipp mask (not NaN-filled)        │
│    • OB == 0 yields inf/nan as a division artifact              │
│                                                                 │
│  Formula:                                                       │
│    T(TOF) = [I_sample(TOF) / I_OB(TOF)] × f_p_charge            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 9: Air Region Correction (Optional)                       │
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
│  Goal: Correct residual fluctuations not captured by p_charge   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 10: Experiment Error Propagation                          │
│  ─────────────────────────────────────                          │
│  Sources:                                                       │
│    • Poisson: σ_N = √(N) for counts                             │
│    • p_charge: σ_p (Gaussian)                                   │
│    • Air region: σ_air (if air correction applied)              │
│                                                                 │
│  Per TOF bin:                                                   │
│                                                                 │
│    σ_T(TOF) = T(TOF) × √[ 1/N_sample(TOF) + 1/N_OB(TOF) +       │
│                           (σ_p_sample/p_sample)² +              │
│                           (σ_p_OB/p_OB)² ]                      │
│                                                                 │
│  If air correction: add (σ_air/<T_air>)² term                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 11: Output                                                │
│  ────────────                                                   │
│  • Transmission: 3D array (TOF, y, x)                           │
│  • Experiment Error: 3D array (same shape)                      │
│  • TOF Bin Edges: 1D array (N_bins + 1)                         │
│  • Dead Pixel Mask: 2D boolean (y, x)                           │
│  • Hot Pixel Mask: 2D boolean (y, x)                            │
│  • Metadata: provenance dict (paths, timestamp, version, ROI)   │
└─────────────────────────────────────────────────────────────────┘
```

---

### B.4 Rebinning Constraints

In histogram mode, rebinning is constrained because events have already been binned by the DAQ pipeline:

| Operation | Supported | Notes |
|-----------|-----------|-------|
| Combine N adjacent TOF bins | Yes | `rebin_tof` — sum counts, merge bin edges |
| Sub-frame (arbitrary) TOF edges | No | Would require re-processing events; edges only on whole frames |
| Heterogeneous (variable-width) bins | Yes (whole frames) | `rebin_by_tof=[[start, stop], ...]` groups whole frames into variable-width bins |
| Mean / median reduction | Yes | `rebin_reduction` on the bin-list path (adjacent-bin `rebin_tof` sums only) |
| Drop frames (gaps) | Yes (avoid for spectral analysis) | Frames covered by no range are dropped silently; one output image per range. The `N+1` edge axis cannot describe the omission exactly (the bin before it is widened) and the images no longer cover adjacent bands — see the TPX1 guide's warning |
| Spatial NxN binning | Yes | Sum counts over the good pixels of each group, the same in sample and OB |

Flexible bin-list rebinning (`rebin_by_tof=[[start, stop], ...]`, half-open frame-index ranges) works
on the histogrammed stack in **both** event mode (applied after event histogramming) and histogram
mode. Each output bin gains a `spectra_tof` coordinate (mean of its member frames' times). See the
TPX1 guide's "Rebinning Constraints" for the full description; the API is
`neunorm.tof.histogram_rebinner.rebin_tof` (a `[[start, stop], ...]` list as `width`, plus a
`reduction`), with the `linear_bin_list` / `log_bin_list` generators alongside it.

**Comparison with Event Mode**:
- Event mode: Full flexibility (any bin scheme, incl. sub-frame edges, from raw events)
- Histogram mode: Combine / regroup existing bins (adjacent sum, or variable-width mean/sum/median
  via the bin list) — no sub-frame edges

---

### B.5 Output Specification

| Output | Dimensions | dtype | Description |
|--------|------------|-------|-------------|
| Transmission | (TOF, y, x) | float32 | TOF-resolved transmission |
| Experiment Error | (TOF, y, x) | float32 | Propagated uncertainty (1σ) |
| TOF Bin Edges | (N_bins+1,) | float64 | Time-of-flight boundaries (μs) |
| Dead Pixel Mask | (y, x) | bool | True = dead pixel |
| Hot Pixel Mask | (y, x) | bool | True = hot pixel |
| Per-bin TOF (`spectra_tof`) | (N_bins,) | float64 | Mean time of each bin's frames (bin-list / mean / median rebin only) |
| Metadata | dict | - | Processing provenance |

**Metadata contents**:
- Input file paths (HDF5 and TIFF, sample and OB)
- Processing timestamp
- ROI applied (if any)
- Software version

---

### B.6 Decision Points

| Step | Decision | Options |
|------|----------|---------|
| 1 | ROI needed? | Crop each frame as it loads, or full frame |
| 2 | Multiple runs? | Combine or single run |
| 4 | Hot pixel method | Statistical / Temporal |
| 5 | Statistics adequate? | Proceed / Recommend rebinning |
| 6 | Rebinning factor | N adjacent bins / Keep original |
| 9 | Air correction? | Apply / Skip |

---

### B.7 Development Components

Histogram mode shares most modules with event mode and TPX1:

| Component | Shared With | Notes |
|-----------|-------------|-------|
| `loaders.tiff_loader` | TPX1 | Load TIFF stacks |
| `loaders.metadata_loader` | TPX1 | Extract TOF bins, p_charge |
| `processing.run_combiner` | Event mode | Sum histograms |
| `loaders.tiff_loader` (`roi=`) | TPX1 | Crop each frame to the ROI as it loads |
| `tof.pixel_detector` | Event mode | Same algorithm |
| `tof.pixel_detector` | Event mode | TPX3-specific |
| `tof.statistics_analyzer` | Event mode | Same algorithm |
| `tof.histogram_rebinner` | TPX1 | Adjacent-bin combining |
| `processing.normalizer` | Event mode | p_charge correction |
| `processing.normalizer` | Event mode | Same algorithm |
| `processing.uncertainty_calculator` | Event mode | Same algorithm |
| `exporters.hdf5_writer` / `exporters.tiff_writer` | Event mode | Same output format (HDF5 + optional TIFF) |

---

### B.8 Validation Criteria

- [ ] TIFF stacks load correctly with proper TOF ordering
- [ ] Transmission values in expected range per TOF bin
- [ ] No NaN except where bad_pixels=True
- [ ] Uncertainty > 0 for all valid pixels
- [ ] Hot pixel mask identifies anomalous pixels
- [ ] Dead pixel mask identifies zero-count pixels
- [ ] TOF bin edges monotonically increasing
- [ ] Rebinning preserves total counts
- [ ] Beam correction factor reasonable

---

## Comparison: Event Mode vs Histogram Mode

| Aspect | Event Mode (Part A) | Histogram Mode (Part B) |
|--------|---------------------|-------------------------|
| Input format | HDF5 events | TIFF stacks |
| Pulse reconstruction | Required | Not needed (DAQ handled) |
| Initial TOF binning | Flexible (native) | Fixed by DAQ |
| Rebinning flexibility | Full (arbitrary bins) | Limited (adjacent bins only) |
| Processing complexity | High | Medium |
| Hot pixel detection | Required | Required |
| Performance | Slower (event processing) | Faster (pre-binned) |
| Use case | Maximum flexibility | Faster processing, standard binning |
