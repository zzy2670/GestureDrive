# Figure inputs

Run `python scripts/build_publication_figures.py` from the repository root. The PNGs and self-contained SVGs use the same source data and layout. For a single plate, append its number. The reference environment used Matplotlib 3.10.8, Microsoft YaHei and DejaVu Sans.

- `scene.png` and `hands.png` are conceptual illustrations generated with OpenAI ImageGen. Their prompts appear below. Rebuilding the plates reuses the saved images.
- `conv1.npy` contains the first convolution from the released merged-label ResNet-18, before per-filter scaling for display. The layer means use the original convolution tensors, before display normalization.
- `rgb0.png` through `rgb4.png` are annotated Protocol B crops in native class order 1–5. The matching `cam` overlays use the released classifier and `gesture_control.visualization.gradcam`. The heatmaps show relative positive contributions within each crop.
- `miss.png` is an annotated fist crop from a photo with no accepted detection. The detector operated on the full image.
- `replay/` contains anonymized display frames and hand crops from `scripts/replay.py`. The paired windows are composites. Their scores come from rerunning the detector and classifier on each composite. The motion traces illustrate the command logic.
- The dashed lines in Figure 4 connect nondominated configurations within each label definition and protocol. The histograms use the 3,600 whole-image timings. The other 3,600 timings measure the classifier alone.

## Scene prompt

Ultra-wide white studio panorama 3:1. Left sleek RGB camera projects translucent teal #0F766E viewing frustum toward two matte ivory articulated hands central, one open palm one closed fist with warm amber #B45309 stop halo. Right compact deep navy aluminum two wheeled differential drive robot teal motion arcs amber braking ring on faint minimal coordinate grid. Isometric 3D technical illustration, Science Robotics, pure white #FFFFFF background. 100% text-free, no letters logos or numerals. Accurate anatomy. Compact margins.

## Gesture strip prompt

Very wide horizontal strip five evenly spaced separate matte ivory articulated CAD hands exactly in this order: V-sign two fingers up, open palm, thumbs-up, thumbs-down, closed fist. Below each respectively small teal forward arrow up, navy reverse arrow down, teal curved left arrow, navy curved right arrow, amber stop ring. Isometric 3D technical illustration, Science Robotics, pure white #FFFFFF background. 100% text-free, no letters logos or numerals. Accurate anatomy. Compact margins.
