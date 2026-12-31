# RGB and semantic reconstructions

[Freiburg 1](#freiburg-1) · [Freiburg 2](#freiburg-2) · [Freiburg 3](#freiburg-3) · [Pioneer](#pioneer) · [Full metrics](full-frame.md)

The left panel renders the final Gaussian map in RGB. The right panel
colors the same Gaussians by [region ID](semantic-regions.md). Gray marks
unassigned Gaussians. Each run assigns its own colors, so compare boundaries
within a scene. Matching colors across runs have no shared meaning.

These are excerpts from the [22 audited runs](full-frame.md). Each clip
samples 60 estimated camera poses from a full sequence. Frame numbers
start at one. The [overhead recordings](splatslam-viewer.md#third-person-recordings)
show separate replays as the map grows.

## Freiburg 1

| RGB input only | Rendered RGB and semantic regions |
|---|:---:|
| **FR1 360**<br>`fr1-360`<br>Frames 485–603 | ![FR1 360 with RGB input only, rendered RGB and region IDs](assets/replays/fr1-360.webp) |
| **FR1 Desk**<br>`fr1-desk`<br>Frames 436–613 | ![FR1 Desk with RGB input only, rendered RGB and region IDs](assets/replays/fr1-desk.webp) |
| **FR1 Desk2**<br>`fr1-desk2`<br>Frames 522–640 | ![FR1 Desk2 with RGB input only, rendered RGB and region IDs](assets/replays/fr1-desk2.webp) |
| **FR1 Plant**<br>`fr1-plant`<br>Frames 207–325 | ![FR1 Plant with RGB input only, rendered RGB and region IDs](assets/replays/fr1-plant.webp) |
| **FR1 Room**<br>`fr1-room`<br>Frames 1,241–1,359 | ![FR1 Room with RGB input only, rendered RGB and region IDs](assets/replays/fr1-room.webp) |
| **FR1 Teddy**<br>`fr1-teddy`<br>Frames 1–119 | ![FR1 Teddy with RGB input only, rendered RGB and region IDs](assets/replays/fr1-teddy.webp) |

## Freiburg 2

| RGB input only | Rendered RGB and semantic regions |
|---|:---:|
| **FR2 Coke**<br>`fr2-coke`<br>Frames 535–653 | ![FR2 Coke with RGB input only, rendered RGB and region IDs](assets/replays/fr2-coke.webp) |
| **FR2 Desk**<br>`fr2-desk`<br>Frames 1–178 | ![FR2 Desk with RGB input only, rendered RGB and region IDs](assets/replays/fr2-desk.webp) |
| **FR2 Flower Bouquet**<br>`fr2-flowerbouquet`<br>Frames 2,305–2,541 | ![FR2 Flower Bouquet with RGB input only, rendered RGB and region IDs](assets/replays/fr2-flowerbouquet.webp) |
| **FR2 XYZ**<br>`fr2-xyz`<br>Frames 2,940–3,176 | ![FR2 XYZ with RGB input only, rendered RGB and region IDs](assets/replays/fr2-xyz.webp) |

## Freiburg 3

| RGB input only | Rendered RGB and semantic regions |
|---|:---:|
| **FR3 Large Cabinet**<br>`fr3-large-cabinet`<br>Frames 730–848 | ![FR3 Large Cabinet with RGB input only, rendered RGB and region IDs](assets/replays/fr3-large-cabinet.webp) |
| **FR3 Office**<br>`fr3-office`<br>Frames 103–280 | ![FR3 Office with RGB input only, rendered RGB and region IDs](assets/replays/fr3-office.webp) |
| **FR3 Teddy**<br>`fr3-teddy`<br>Frames 1,980–2,157 | ![FR3 Teddy with RGB input only, rendered RGB and region IDs](assets/replays/fr3-teddy.webp) |
| **FR3 Walking XYZ**<br>`fr3-walking-xyz`<br>Frames 495–613 | ![FR3 Walking XYZ with RGB input only, rendered RGB and region IDs](assets/replays/fr3-walking-xyz.webp) |

## Pioneer

Each pair uses the same frame numbers and FoundationGeo predictions.
[Graph fusion](inputs.md#wheel-odometry) uses wheel odometry to help
initialize camera motion. The [paired metrics](full-frame.md#pioneer-with-and-without-wheel-odometry)
cover each complete drive. The two animations load independently.

### FR2 Pioneer 360

`fr2-pioneer-360` · Frames 120–297

| RGB input only | RGB with wheel odometry |
|:---:|:---:|
| ![FR2 Pioneer 360 with RGB input only, rendered RGB and region IDs](assets/replays/fr2-pioneer-360.webp) | ![FR2 Pioneer 360 with wheel fusion, rendered RGB and region IDs](assets/replays/fr2-pioneer-360-wheels.webp) |

### FR2 Pioneer SLAM

`fr2-pioneer-slam` · Frames 2,699–2,876

| RGB input only | RGB with wheel odometry |
|:---:|:---:|
| ![FR2 Pioneer SLAM with RGB input only, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam.webp) | ![FR2 Pioneer SLAM with wheel fusion, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam-wheels.webp) |

### FR2 Pioneer SLAM2

`fr2-pioneer-slam2` · Frames 1,643–1,820

| RGB input only | RGB with wheel odometry |
|:---:|:---:|
| ![FR2 Pioneer SLAM2 with RGB input only, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam2.webp) | ![FR2 Pioneer SLAM2 with wheel fusion, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam2-wheels.webp) |

### FR2 Pioneer SLAM3

`fr2-pioneer-slam3` · Frames 775–952

| RGB input only | RGB with wheel odometry |
|:---:|:---:|
| ![FR2 Pioneer SLAM3 with RGB input only, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam3.webp) | ![FR2 Pioneer SLAM3 with wheel fusion, rendered RGB and region IDs](assets/replays/fr2-pioneer-slam3-wheels.webp) |

Reconstructed from [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) by J. Sturm et al., IROS 2012, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
