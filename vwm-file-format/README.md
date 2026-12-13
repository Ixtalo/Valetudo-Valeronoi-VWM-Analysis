# VWM File Format Specification

**Valetudo WiFi Map (`.vwm`)** – A JSON-based file format that combines a robot vacuum map (from [Valetudo](https://valetudo.cloud/)) with WiFi signal strength measurements.

## Overview

A `.vwm` file is a standard JSON document with three top-level fields:

| Field          | Type    | Description                                |
|----------------|---------|--------------------------------------------|
| `version`      | Integer | Document version (currently always `1`)    |
| `measurements` | Array   | WiFi signal strength measurements          |
| `map`          | Object  | The robot vacuum map (`ValetudoMap`)        |

## Coordinate System

- All coordinates are expressed in **pixel units**.
- Multiply by `pixelSize` (in mm) to convert to real-world millimeters.
- Example: A map of size `{x: 6554, y: 6554}` with `pixelSize: 5` represents ≈ 32.77 m × 32.77 m.

---

## `measurements[]` – WiFi Signal Measurements

Each entry records one WiFi measurement at a specific map position.

| Field  | Type          | Description                              |
|--------|---------------|------------------------------------------|
| `x`    | Integer       | X pixel coordinate of the measurement    |
| `y`    | Integer       | Y pixel coordinate of the measurement    |
| `wifi`  | Integer       | WiFi network index (0-based)             |
| `data` | Array[Integer]| Signal strength values in dBm            |

**Example:**

```json
{ "x": 346, "y": 622, "wifi": 0, "data": [-49, -46] }
```

## Document Structure (Tree)

```text
*.vwm
├── version: 1
├── measurements[]: WiFi measurements
│   └── {x, y, wifi, data[]}
└── map (ValetudoMap)
    ├── pixelSize: 5
    ├── size: {x, y}
    ├── metaData: {nonce, totalLayerArea, version}
    ├── entities[]: Map entities
    │   ├── PointMapEntity (robot_position, charger_location)
    │   ├── PolygonMapEntity (no_go_area)
    │   └── PathMapEntity (path)
    └── layers[]: MapLayer
        ├── type: "segment" (rooms)
        │   └── compressedPixels + dimensions + metaData(name, segmentId, area)
        └── type: "wall"
            └── compressedPixels + dimensions + metaData(area)
```


## Minimal Example

```json
{
  "version": 1,
  "measurements": [
    { "x": 346, "y": 622, "wifi": 0, "data": [-49, -46] }
  ],
  "map": {
    "__class": "ValetudoMap",
    "pixelSize": 5,
    "size": { "x": 6554, "y": 6554 },
    "metaData": { "nonce": "2e52917f-a726-4a16-b3ce-655948ecf9cf", "totalLayerArea": 586125, "version": 2 },
    "entities": [
      { "__class": "PointMapEntity", "type": "robot_position", "metaData": { "angle": 277 }, "points": [3275, 3258] },
      { "__class": "PointMapEntity", "type": "charger_location", "metaData": { "angle": 87 }, "points": [3238, 3276] },
      { "__class": "PolygonMapEntity", "type": "no_go_area", "metaData": {}, "points": [3300, 2955, 3415, 2955, 3415, 3315, 3300, 3315] },
      { "__class": "PathMapEntity", "type": "path", "metaData": {}, "points": [3277, 3259, 3276, 3258] }
    ],
    "layers": [
      {
        "__class": "MapLayer",
        "type": "segment",
        "pixels": [],
        "compressedPixels": [667, 539, 2, 667, 540, 3],
        "dimensions": {
          "pixelCount": 392,
          "x": { "avg": 671, "max": 680, "mid": 671, "min": 662 },
          "y": { "avg": 553, "max": 563, "mid": 551, "min": 539 }
        },
        "metaData": { "active": false, "area": 9800, "name": "EG-WC", "segmentId": "1", "source": "regular" }
      },
      {
        "__class": "MapLayer",
        "type": "wall",
        "pixels": [],
        "compressedPixels": [640, 531, 22, 640, 532, 1],
        "dimensions": {
          "pixelCount": 1520,
          "x": { "avg": 634, "max": 688, "mid": 632, "min": 576 },
          "y": { "avg": 636, "max": 823, "mid": 677, "min": 531 }
        },
        "metaData": { "area": 38000 }
      }
    ]
  }
}
```

## JSON Schema

The formal schema is defined in `vwm.schema.json` (JSON Schema Draft-07).


## Related Projects

Valetudo – Open-source robot vacuum control software
