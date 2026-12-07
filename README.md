# Sparse Circuit Simulator
A SPICE-inspired educational linear circuit simulator. Parses a small RLC netlist and stamps sparse modified nodal analysis (MNA) matrices. Supports resistors, capacitors, inductors, independent voltage/current sources, DC operating points, AC sweeps, and fixed-step backward Euler transient analysis.

## Run
```bash
pip install -r requirements.txt
python -m pytest -q
python demo.py
```

## Netlist format
One component per line: `name positive_node negative_node value` in SI units; ground is `0`. First letter determines type (R/C/L/V/I). Example:
```
V1 in 0 1
R1 in out 1000
C1 out 0 1e-6
```

## Mathematics
MNA builds G x + C dx/dt = b, with node voltages and branch currents as unknowns. DC solves G x=b; AC solves (G+jwC)x=b; backward Euler solves (G+C/dt)x_next=b_next+C x_prev/dt. Sparse CSC matrices and reusable LU factorization avoid repeated dense matrix inversion. Tests compare a voltage divider, RC frequency/step response and RL frequency response against analytical solutions.

![RC validation](results/rc-validation.png)

See [numerical errors](results/validation.txt). No physical measurements were taken.

## Limitations
Linear circuits only; no semiconductor models, dependent sources, adaptive time stepping, SPICE syntax compatibility, or automated initial-condition consistency checks. Transient starts from a user-specified state or zero; ideal-source constraints are enforced after the first step. Singular circuits may produce solver warnings. Source amplitude is constant unless a custom transient RHS function is supplied.

## Advanced nonlinear extension

`nonlinear.py` supports Shockley diodes, a simplified long-channel square-law NMOS (including channel-length modulation), sparse analytic Jacobians, source stepping, damped Newton–Raphson, bias-linearized AC analysis and adaptive implicit transient analysis.

The modified nodal system is a differential-algebraic equation `C dx/dt + G x + f(x) = b(t)`. DC solves `G x + f(x) − b = 0`; Newton solves `(G + J_f) Δx = −r` with backtracking. Small-signal response solves `(G + J_f(x_bias) + jω C) δx = δb`. Backward Euler solves `(G + C/h)x_next + f(x_next) = b_next + C x_prev/h`. Adaptive integration uses two half steps versus one full step with a scaled infinity-norm error indicator; it accepts the half-step solution. The indicator is local, not a global error bound.

Extended netlist syntax (SI units, ground `0`):

```text
V1 in 0 1
R1 in out 1000
D1 out 0 1e-12 0.02585
```

`Dname anode cathode Is nVt`; `Mname drain gate source beta Vth lambda` (beta in A/V², lambda in 1/V). The gate is insulated in this simplified model. Independent AC excitation is passed as a vector in the same MNA ordering as `rhs`; DC sources may be supplied via a time-dependent RHS callback for transient analysis.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python demo.py
python advanced_demo.py
```

![Nonlinear solver validation](results/nonlinear_validation.png)

Validation: diode bias agrees with an independent scalar root to 2.42e-11 V; common-source small-signal gain matches -1 V/V; adaptive RC maximum voltage error is 1.6244 mV over 163 accepted steps. Automated tests also check the analytic Jacobian against central finite differences and the original linear DC/AC/transient cases.

### Limitations
Educational device models, not foundry/BSIM models; no body effect, body diode, temperature dependence, transistor capacitances or SPICE netlist compatibility. A 1 pS shunt regularizes nonlinear device nodes. The diode exponential is linearly continued above 40 thermal voltages for overflow control. Mixed-unit MNA variables share scalar tolerances, and stiff or inconsistent circuits may fail. No schematic GUI, hardware measurements or commercial simulator comparison. AI-assisted reference implementation for independent review and extension.
