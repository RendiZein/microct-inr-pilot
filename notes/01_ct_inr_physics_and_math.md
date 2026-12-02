# First-Principles Physics & Mathematical Formulation of MicroCT-INR-Pilot

This technical note records the exact physical forward models, variational optimization baselines, coordinate-based Implicit Neural Representations (INRs), differentiable scanner self-calibration, and PDE-coupled dynamic flow reconstruction implemented in `03_pilot_research/microct_inr_pilot/`.

---

## 1. Beer–Lambert X-Ray Attenuation & Real Scanner Flux Drift

In monochromatic X-ray transmission micro-CT, the expected photon count $I(\theta, u)$ recorded at projection angle $\theta$ and detector channel $u$ obeys the Beer–Lambert law:

$$
I(\theta, u) = I_{\text{dark}}(u) + \bigl(I_{\text{flat}}(u) - I_{\text{dark}}(u)\bigr)\exp\!\left(-\int_{\mathcal{L}(\theta, u)} \mu(\mathbf{x})\,\mathrm{d}s\right)
$$

Flat-field and dark-current normalization yields the measured optical depth (line integral):

$$
p_{\text{exp}}(\theta, u) = -\ln\!\left(\frac{I(\theta, u) - I_{\text{dark}}(u)}{I_{\text{flat}}(u) - I_{\text{dark}}(u)}\right)
$$

### Real Hardware Non-Idealities in CWI FleX-ray (`Zenodo 19933727`)
In the real experimental laser-cut PMMA Shepp–Logan dataset (Thomsen, Wang, Lucka, & Demircan-Tureyen, ICIP 2026 / `arXiv:2602.12755`), averaging the pre-scan (`io000000.tif`) and post-scan (`io000001.tif`) flat-fields reveals a **+1.46% X-ray tube flux drift** across the 901-projection acquisition. Consequently, outer air rays (which physically have $\mu = 0$) exhibit a systematic negative offset $b_{\text{air}} \approx -0.0121$ (63.1% of sinogram entries are slightly negative), alongside polychromatic beam hardening, scatter, and sub-millimeter mechanical center-of-rotation (COR) tolerances.

---

## 2. Exact Millimeter Fan-Beam Geometry & Autograd Adjoint

Following the `cwi-flexray-2022-10-28` calibration profile (`SOD = 234.920 mm`, `SDD = 400.001 mm`, `ODD = 165.081 mm`, `det_pixel = 0.2992 mm`, `478` binned detector pixels, `FOV = 36.901 mm`), each detector channel $u_j$ in the laboratory frame has coordinates:

$$
x_{\text{det}}(u_j; \Delta u) = (t_{\text{det}} - t_{\text{obj}}) + u_j + \Delta u, \qquad y_{\text{det}} = \text{ODD}
$$

with source position $(x_{\text{src}}, y_{\text{src}}) = (t_{\text{tube}} - t_{\text{obj}}, -\text{SOD})$ and unit ray direction $\hat{\mathbf{d}}(u_j; \Delta u)$. Points along the ray $\mathbf{r}_{\text{lab}}(s) = \mathbf{r}_{\text{src}} + s\hat{\mathbf{d}}$ are rotated into the object frame by gantry angle $\theta$:

$$
\begin{pmatrix} x_{\text{obj}} \\ y_{\text{obj}} \end{pmatrix} =
\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
\begin{pmatrix} x_{\text{lab}} \\ y_{\text{lab}} \end{pmatrix}
$$

### Discretization & Exact Adjoint Identity
For discrete voxel baselines, the forward operator $\mathcal{A}: \mathbb{R}^{H\times W} \to \mathbb{R}^{V\times D}$ evaluates bilinear interpolation (`torch.nn.functional.grid_sample`) along $S$ uniformly spaced ray samples with step $\Delta s$:

$$
(\mathcal{A}x)_{v,j} = \Delta s \sum_{m=1}^{S} x\bigl(\mathbf{r}_{\text{obj}}(\theta_v, u_j, s_m)\bigr)\,\mathbb{I}_{\text{FOV}} + b_{\text{air}}
$$

Because `grid_sample` is linear in $x$, the exact discrete adjoint $\mathcal{A}^\top y$ is obtained to floating-point precision via a reverse-mode vector-Jacobian product (VJP), satisfying $\langle \mathcal{A}x, y \rangle = \langle x, \mathcal{A}^\top y \rangle$ up to $\sim 10^{-6}$ relative error (verified in `test_fanbeam_adjoint_identity`).

---

## 3. Classical Convex Baselines (`CGLS`, `FISTA-TV`, `Ramp-FBP`)

1. **CGLS (Conjugate Gradient Least Squares):** Solves $\min_{x \ge 0} \tfrac{1}{2}\|\mathcal{A}x - y\|_2^2$ via Krylov iterations with implicit early-stopping regularization against noise semi-convergence. Serves both as the 901-view reference (`x_orig`) and sparse-view unregularized baseline.
2. **FISTA-TV (Accelerated Proximal Gradient with Isotropic Total Variation):**
   $$
   \min_{x \ge 0} \; \frac{1}{2}\|\mathcal{A}x - y\|_2^2 + \lambda_{\text{TV}}\sum_{i,j}\sqrt{(\nabla_x x)_{i,j}^2 + (\nabla_y x)_{i,j}^2}
   $$
   Uses power iteration to estimate the exact Lipschitz constant $L = \|\mathcal{A}^\top \mathcal{A}\|_2$ for guaranteed step-size stability $\alpha = 1/(1.05 L)$, combined with Chambolle's (2004) dual projection inner solver.
3. **Windowed Ramp-FBP:** Applies a Hann-apodized Ram-Lak filter along the detector axis in the Fourier domain followed by adjoint backprojection on discrete single-rotation windows.

---

## 4. Coordinate-Based INRs & Joint Differentiable Self-Calibration

Rather than storing attenuation on a fixed voxel grid, an Implicit Neural Representation parameterizes the continuous attenuation field directly as a neural network $f_\theta: [-1, 1]^2 \to \mathbb{R}_{\ge 0}$ (using Softplus activation for physical non-negativity):

- **Random Fourier Feature (RFF) MLP (`FourierFeatureINR`):**
  $$
  \gamma(\mathbf{x}) = \bigl[\mathbf{x},\; \sin(2\pi \mathbf{B}\mathbf{x}),\; \cos(2\pi \mathbf{B}\mathbf{x})\bigr], \qquad \mathbf{B}_{ij} \sim \mathcal{N}(0, \sigma^2)
  $$
  Overcomes the spectral bias of standard ReLU MLPs (Tancik et al., NeurIPS 2020), allowing sharp PMMA boundaries and fine holes to be represented smoothly.
- **Sinusoidal Representation Network (`SirenINR`):**
  $$
  \mathbf{h}_{\ell+1} = \sin(\omega_0 (\mathbf{W}_\ell \mathbf{h}_\ell + \mathbf{b}_\ell))
  $$
  With principled variance-preserving initialization (Sitzmann et al., NeurIPS 2020), ensuring well-conditioned spatial derivatives.

### Differentiable Scanner Self-Calibration (`SelfCalibratedFanBeamINR`)
Unlike discrete grid solvers where mechanical alignment must be fixed prior to reconstruction, ray-marching directly through $f_\theta(\mathbf{r}_{\text{obj}}(\theta, u; \Delta u))$ makes the forward model end-to-end differentiable with respect to physical scanner parameters:

$$
\min_{\theta,\,\Delta u,\,b_{\text{air}}} \; \mathbb{E}_{(\theta_v, u_j)}\!\left[\Bigl(\Delta s \sum_{m=1}^{S} f_\theta\bigl(\mathbf{r}_{\text{obj}}(\theta_v, u_j, s_m; \Delta u)\bigr) + b_{\text{air}} - p_{\text{exp}}(\theta_v, u_j)\Bigr)^2\right] + \lambda_{\text{TV}}\,\mathbb{E}_{\mathbf{x}}\bigl[\|\nabla_{\mathbf{x}} f_\theta(\mathbf{x})\|_2\bigr]
$$

Here $\Delta u \in [-2, 2]\,\text{mm}$ absorbs uncalibrated COR/detector lateral drift, while $b_{\text{air}} \in [-0.1, 0.1]$ absorbs real X-ray tube flux drift — learned purely from sparse projections after a 100-step warmup.

---

## 5. Continuous 2D+t Dynamic $\mu$CT & Direct PDE-Coupled Flow-INR (`FWO G072826N`)

In continuous-rotation dynamic $\mu$CT (UGCT / `DYRECT` / `CTracks`), each projection angle $\theta_k$ is acquired at its own unique continuous timestamp $t_k \in [0, 1]$. Binning projections into discrete rotation windows induces motion blur and caps temporal precision at one full rotation.

### Anti-Inverse-Crime Porous-Media Fluid-Invasion Model
Our benchmark phantom consists of a static circular rock core containing three heterogeneous horizontal pore channels with analytical parabolic Hagen–Poiseuille velocity profiles:

$$
v_x(y) = v_{\max, c}\!\left(1 - \left(\frac{y - y_c}{h_c}\right)^2\right), \qquad v_y(y) = 0 \quad \Longrightarrow \quad \nabla \cdot \mathbf{v} = \frac{\partial v_x}{\partial x} + \frac{\partial v_y}{\partial y} \equiv 0
$$

The fluid attenuation inside each pore satisfies the exact advection identity $\mu_{\text{fluid}}(x, y, t) = g\bigl(x - v_x(y)t\bigr)$, guaranteeing $\partial_t \mu + \mathbf{v} \cdot \nabla \mu = 0$ analytically. Ground-truth projections are simulated directly from the continuous analytical function at $2\times$ ray supersampling (`256` steps vs. `128` during reconstruction) with Poisson photon counting noise ($I_0 = 2.5\times 10^4$) in transmission space to strictly avoid inverse crime.

### Joint Reconstruction & Flow Analysis (`PhysicsCoupledFlowINR`)
Directly instantiating the core vision of **FWO `G072826N`** (*Joint Dynamic $\mu$CT Reconstruction and Analysis using INRs*), we jointly train:
1. A continuous space-time attenuation INR $f_\theta(x, y, t) \ge 0$, and
2. A continuous pore-space velocity field INR $\mathbf{v}_\phi(x, y) = \bigl(v_{\phi,x}(x,y),\, v_{\phi,y}(x,y)\bigr)$

directly from the raw continuous-timestamp projections via shuffled ordered-subset view batching (matching `CTracks`/`CTrex`) and exact automatic differentiation:

$$
\mathcal{L}(\theta, \phi) = \mathcal{L}_{\text{Radon}}(\theta) + \lambda_{\text{TV}}\mathcal{L}_{\text{TV}}(\theta) + \lambda_{\text{adv}}\,\mathbb{E}_{\Omega_{\text{pore}}}\!\left[\left(\frac{\partial f_\theta}{\partial t} + \mathbf{v}_\phi \cdot \nabla_{\mathbf{x}} f_\theta\right)^2\right] + \lambda_{\text{div}}\,\mathbb{E}_{\Omega_{\text{pore}}}\!\left[\left(\nabla \cdot \mathbf{v}_\phi\right)^2\right] + \lambda_{\text{bc}}\,\mathbb{E}_{\partial\Omega_{\text{wall}}}\!\left[\|\mathbf{v}_\phi\|_2^2\right]
$$

This single unified optimization yields:
- **Sub-rotation temporal fidelity:** Continuous querying of $f_\theta(x,y,t)$ recovers `DYRECT`-style fluid arrival times $t^*(x, y)$ at fractions of a CT rotation.
- **Direct flow-field extraction:** $\mathbf{v}_\phi(x, y)$ is learned directly from raw projection data without requiring frame-by-frame discrete segmentation or post-hoc optical flow.
- **Massive memory compression:** Replacing dense space-time voxel arrays with compact neural weights scales favorably toward 4D ($1024^3 \times 100$) synchrotron and laboratory $\mu$CT scans.
