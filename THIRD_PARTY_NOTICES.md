# Third-party notices

optopro is licensed under the BSD 3-Clause License (see [LICENSE](LICENSE)). Parts of
it are adapted from other projects, under their own licenses:

## cedalion

`optopro/_cedalion/` holds the modules of cedalion 25.1.0 that optopro uses, unchanged
except for their import lines, the name of the data package and the unit definitions in
`physunits.py`.
`optopro/fnirs/ar_irls.py` is adapted from cedalion's `cedalion.math.ar_irls.ar_irls_GLM`
and `cedalion.math.ar_model.bic_arfit`, and `optopro/fnirs/regressors.py` from its
`cedalion.models.glm.design_matrix.drift_cosine_regressors` and `hrf_extract_regressors`
and `cedalion.dataclasses.get_spatial_dimension`, <https://github.com/ibs-lab/cedalion>.
`tests/cedalion_ar_irls.py`, the reference of a test, is those two functions of
cedalion's development version, unchanged but for their imports.
`optopro/_cedalion/sim/` is cedalion's `cedalion.sim.synthetic_artifact` and, of
`cedalion.sim.synthetic_hrf`, the function `build_spatial_activation` alone (imports changed).

```
Copyright 2024-2025 The Cedalion Developers

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT
OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

## MCX-CL (pmcxcl)

The Monte Carlo simulation of the light (`optopro.extras.sensitivity`) runs MCX-CL through
its Python package `pmcxcl`, which `pip` installs beside optopro; none of its code is
included here. It is licensed under the GNU General Public License v3,
<https://github.com/fangq/mcxcl>. When you publish results made with the simulation, cite:

Leiming Yu, Fanny Nina-Paravecino, David Kaeli and Qianqian Fang, "Scalable and massively
parallel Monte Carlo photon transport simulations for heterogeneous computing platforms",
J. Biomed. Opt. 23(1), 010504 (2018), <https://doi.org/10.1117/1.JBO.23.1.010504>.

## ICBM 152 head model

`data/mc/motor_cortex_cap.sensitivity.nc.gz` and
`SL16DL15.cross_section.npz` there are derived from the MNI ICBM 152 head model as cedalion
provides it: simulations of the light in that head, and one slice of its tissues, not the
head itself, which cedalion downloads when it is used.

Copyright (C) 1993-2009 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological
Institute, McGill University. <https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/>

## Data files in `optopro/_cedalion/data`

They come with cedalion, which took them from elsewhere:

- `prahl_absorption_spectrum.tsv`: the molar extinction coefficients of haemoglobin compiled by
  Scott Prahl (Oregon Medical Laser Center, <https://omlc.org/spectra/hemoglobin/>) from data of
  W. B. Gratzer and N. Kollias, as distributed with Homer2/3 (Copyright 2004-2006 The General
  Hospital Corporation and President and Fellows of Harvard University).
- `measfunc_table.npy`: the table of measuring functions of ICA by entropy bound minimization
  (Xi-Lin Li and Tülay Adali, IEEE Trans. Signal Processing 58, 2010), from the MATLAB code of the
  MLSP Lab, University of Maryland, Baltimore County (<https://mlsp.umbc.edu/resources.html>). Only
  the optional BLISSARD method (`optopro.extras`) uses it.
