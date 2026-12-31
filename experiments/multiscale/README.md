# Multiscale point rendering pilot

This standalone PyTorch experiment tests a [TRIPS](https://linus-franke.com/trips/)-inspired
footprint. Each projected point contributes to four neighboring pixels at up
to two adjacent pyramid levels. The weights interpolate in log₂ radius.
The renderer expands each level by nearest neighbor, combines each point's
weights, then composites points front to back with a stable depth sort.

`point_splat.render` takes projected pixel coordinates, axial depth in metres,
RGB, opacity, radius in pixels and output dimensions. It returns premultiplied
RGB, expected depth and alpha. Uncovered pixels have zero depth.

Run the synthetic checks on CPU from the repository root with PyTorch installed.

```sh
cd experiments/multiscale
python -m unittest -v
```

In the 5 × 5 partial occlusion test, the nearer green point contributes 0.5
and the farther red point contributes 0.375. The expected depth is 13/7 m.
The tests also check gradients within cells at fixed depth order and continuity
across pyramid boundaries.

The dense reference uses O(N × H × W) memory. Keep inputs small. It omits
the learned decoder, camera tracking and online mapping. These checks establish
neither reconstruction quality nor speed on SLAM datasets.
