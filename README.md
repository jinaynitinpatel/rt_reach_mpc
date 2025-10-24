# Crazyflie MPC with Zonotope Tubes

This repo runs a Crazyflie quadrotor simulation with **tube constraints** built from forward reachable sets (FRS) using **zonotopes**. The MPC has two variants:

- **CasADi (default in `new.py`)** — nonlinear program (via IPOPT) on a linearized discrete model each step.
- **CVXPY (legacy)** — previous version formulated as a QP (e.g., OSQP). Kept here for reference; current script uses CasADi.

## Quick Start

```bash
# (Recommended) create env
conda create -n cf-mpc python=3.11 -y
conda activate cf-mpc

# Install deps
pip install numpy scipy matplotlib casadi
# (Optional, for legacy solver)
pip install cvxpy osqp
