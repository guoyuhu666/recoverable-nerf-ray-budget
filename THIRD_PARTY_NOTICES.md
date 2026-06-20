# Third-party notices

This artifact includes and modifies code derived from NeRF/PyTorch
implementations. The included `code/nerf-ours/LICENSE` file preserves the
upstream MIT license notice from bmild's NeRF implementation.

The supplemental `code/nerfpp-ours/` implementation is adapted from a
NeRF++-style training code path for the sole purpose of evaluating whether the
recoverable image-space ray-budget controller can be integrated into a second
ray-based NeRF backbone. The repository preserves the modified source files and
configuration files used for that transfer probe; users should also cite the
original NeRF++ work when relying on this component.

The Blender synthetic dataset is not redistributed here. Users should download
it from the original NeRF project and cite the original NeRF paper and dataset
source as appropriate.

The runtime summaries and diagnostic figures in this repository are generated
from the authors' experiments for the manuscript resubmission.
