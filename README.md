# Valetudo WiFi Map (VWM) Signal Analyzer

Analyze and visualize WiFi signal strength data from [Valetudo](https://valetudo.cloud/) / [Valeronoi](https://github.com/ccoors/Valeronoi) WiFi map exports across multiple time points.

## Dashboard

```bash
streamlit run dashboard.py -- <INPUTFOLDER>  # loads all *.vwm files from the folder
```

![Dashboard](./doc/dashboard_1.jpg)

![Dashboard](./doc/dashboard_2.jpg)

![Dashboard](./doc/dashboard_3.jpg)

## Usage

```bash

### Single file
python vwm_analysis.py data/scan.vwm

### Multiple time points (sorted by file mtime)
python vwm_analysis.py data/*.vwm
```

## Input Format

`.vwm` files are JSON documents exported by Valeronoi containing:

- `map` – Valetudo map with RLE-compressed room segments and walls
- `measurements[]` – WiFi signal readings at specific coordinates
- `version` – Document format version

See the schema in the project for full structure details.

## How It Works

```text
Load .vwm files
    │
    ├─► Decode segments (RLE → pixel sets)
    ├─► Auto-detect coordinate transform (scale + offset)
    ├─► Filter outliers (spatial MAD + signal IQR)
    ├─► Assign measurements to rooms
    ├─► Compute statistics
    │
    ├─► Interpolate heatmap (scipy griddata, linear + nearest fallback)
    └─► Generate plots (matplotlib)
```
