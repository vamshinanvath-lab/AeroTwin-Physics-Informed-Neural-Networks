# AeroTwin: Physics-Informed Neural Networks

## 1. Project Objective

Develop a Physics-Informed Neural Network (PINN) to predict two-dimensional aerodynamic flow around an airfoil.

## 2. Physical System

- Airfoil: NACA 0012
- Flow dimension: Two-dimensional (2D)
- Fluid: Air
- Governing physics: Compressible Euler equations
- Flow assumption: Inviscid flow

## 3. Model Inputs

- Spatial coordinate x
- Spatial coordinate y

## 4. Model Outputs

- Density (rho)
- Horizontal velocity (u)
- Vertical velocity (v)
- Pressure (p)

## 5. Proposed Methodology

1. Generate NACA 0012 airfoil geometry.
2. Define the computational domain.
3. Formulate governing equations.
4. Define initial and boundary conditions.
5. Develop the PINN using PyTorch.
6. Implement physics-based loss functions.
7. Train and evaluate the model.
8. Compare predictions with reference CFD results.

## 6. Expected Results

- Airfoil geometry visualization.
- Predicted velocity distribution.
- Predicted pressure distribution.
- Physics residual plots.
- Model evaluation and comparison.

## 7. Pending Mentor Confirmation

- Steady-state or unsteady flow.
- Freestream Mach number.
- Angle of attack.
- Computational domain dimensions.
- Reference CFD dataset requirements.
- Expected evaluation criteria.
