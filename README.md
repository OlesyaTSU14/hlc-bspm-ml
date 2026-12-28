#### Effect of the Lidar Measurement Technique on Identifying High-Level Cloud Characteristics
Python codebase for polarization lidar analysis of high-level clouds (HAMPL, Tomsk State University). Reproduces statistical tests and ML classification (CART, k-NN) of backscattering phase matrix elements collocated with ERA5 reanalysis across sequential and parallel acquisition modes (RSF, Grant 24-72-10127).

#### Overview
The codebase implements the comparative analysis of sequential (2009–2015) and parallel (2016–2026) polarization lidar signal acquisition modes using the High-Altitude Matrix Polarization Lidar (HAMPL) at National Research Tomsk State University (TSU). Specifically, the notebook performs:
1. ERA5 Collocation: Matching lidar-derived backscattering phase matrix (BSPM) profiles (150 m vertical resolution, 0–15 km altitude) with vertical profiles of air temperature and atmospheric pressure from the ERA5 reanalysis.
2. Statistical Distribution Analysis: Probability density estimation of the diagonal BSPM elements (m₂₂, m₃₃, m₄₄) and two-sample Kolmogorov–Smirnov / Pearson's χ² hypothesis testing.
3. Thermodynamic Regime Classification: Supervised binary classification (Decision Tree CART and k-Nearest Neighbors) in the temperature–pressure (T, P) coordinate space to delineate dominant ice crystal habit zones.
4. Specularity & Anisotropy Evaluation: Filtering of specular high-level clouds (horizontally oriented ice crystals) and assessment of instantaneous optical anisotropy (m₃₃ ≠ m₄₄).


#### Authors 
Ivan Akimov  
Olesia kuchinskaia   
Maxim Penzin  
Roman Ostanin
