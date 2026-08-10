# Spin-anisotropic Hubbard VMC

This directory contains the VMC implementation and executable workflows.

Run commands from the workspace root:

```powershell
python vmc_project/run_vmc.py
python vmc_project/run_gutzwiller_vmc.py
python vmc_project/scan_uv_gutzwiller_multistart.py --resume
```

Run the unit-test suite with:

```powershell
python -m unittest discover -s tests -t . -v
```

`tests/manual_hubbard_small.py` is a standalone, computationally expensive
mean-field/KPM validation script and is intentionally excluded from automatic
unit-test discovery.
