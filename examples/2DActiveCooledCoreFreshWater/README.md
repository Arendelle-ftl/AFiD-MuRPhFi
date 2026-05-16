# 2DActiveCooledCoreFreshWater

This example sets up a 2D phase-field freezing problem with an actively cooled circular core at the domain center.

## Physics and model choices
- 2D domain (`NZM=1`, `NZMR=1`) with phase-field enabled (`FLAGPF=1`, `MULTIRES=1`).
- Fresh water only (`FLAGSAL=0`).
- Phase variable: `phi=1` ice, `phi=0` liquid, interface at `phi=0.5`.
- Initial condition (`pf_IC=10`): circular ice shell using a smooth tanh transition.
- Actively cooled core (`r < r_core`) is forced every time step to:
  - `T = T_core`
  - `phi = 1`
  - `u = 0`

## Build
From repository root:

```bash
make clean
make
```

(If your setup uses another target/build system, use your usual AFiD-MuRPhFi build command.)

## Run
From this example directory:

```bash
cp bou.in ../../
cd ../../
mpiexec -n 1 afid 1 1
```

## Diagnostics post-processing
After simulation output is written:

```bash
python tools/postprocess_active_core.py --outputdir outputdir
```

This script writes:
- `outputdir/active_core_diagnostics.csv`
- `outputdir/active_core_diagnostics.png`

### Diagnostic definitions
- `S(t)`: ice area from cells where `phi >= 0.5`.
- `epsilon2(t)`: anisotropy from a `cos(2 theta)` projection of the ice shape.
- `H(t) = (dS/dt)/S`: area growth-rate measure.
- `H_parallel`, `H_perp`: directional growth proxies from interface heat flux weighting.
- `sigma2 = (H_parallel - H_perp)^2 / 3`.
- `q_n = -grad(T)·n`: interface-normal heat flux estimate near `phi=0.5`.
- `Nu(theta,t)`: local Nusselt-like flux from `q_n`.
- `mean Nu`: average of `Nu` over interface samples.
- `xi2(t)`: `cos(2 theta)` projection of flux anisotropy.

## Expected validation behavior
- No convection (`active_T=0`): nearly isotropic growth (`epsilon2 ~ 0`, `xi2 ~ 0`).
- Convection enabled (`active_T=1`): small but finite shape anisotropy and non-zero flux anisotropy (`epsilon2` small, `xi2 != 0`).

## Optional freshwater density-anomaly extension
Current implementation uses generic linear Boussinesq buoyancy (`active_T=1`).
To model freshwater density anomaly, replace the linear buoyancy law with:

\[
\rho(T)=\rho_0\left(1-\alpha_*|T-T_c|^q\right)
\]

Suggested insertion point: temperature buoyancy forcing routine in the momentum RHS, where linear `beta*T` is currently applied.
