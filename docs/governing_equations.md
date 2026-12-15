
# AeroTwin: Governing Equations and Boundary Conditions

## 1. Introduction

This document describes the governing physical equations
and boundary conditions used in the AeroTwin project.

The project focuses on two-dimensional compressible
inviscid airflow around a NACA 0012 airfoil using
Physics-Informed Neural Networks (PINNs).

## 2. Physical System and Assumptions

- Airfoil: NACA 0012
- Flow dimension: Two-dimensional (2D)
- Fluid: Air
- Flow type: Compressible
- Flow assumption: Inviscid
- Fluid model: Ideal gas
- Specific heat ratio (gamma): 1.4

## 3. Model Variables

| Symbol | Description | Unit |
|---|---|---|
| rho | Density | kg/m^3 |
| u | X-direction velocity | m/s |
| v | Y-direction velocity | m/s |
| p | Static pressure | Pa |
| E | Total energy per unit volume | J/m^3 |

## 4. Governing Equations

The two-dimensional compressible Euler equations
represent conservation of mass, momentum and energy.

### 4.1 Conservation of Mass

d(rho)/dt + d(rho*u)/dx + d(rho*v)/dy = 0

This equation ensures conservation of mass.

### 4.2 X-Momentum Conservation

d(rho*u)/dt + d(rho*u^2 + p)/dx
+ d(rho*u*v)/dy = 0

This equation represents momentum conservation
in the horizontal direction.

### 4.3 Y-Momentum Conservation

d(rho*v)/dt + d(rho*u*v)/dx
+ d(rho*v^2 + p)/dy = 0

This equation represents momentum conservation
in the vertical direction.

### 4.4 Energy Conservation

d(E)/dt + d(u*(E+p))/dx
+ d(v*(E+p))/dy = 0

Total energy per unit volume:

E = p/(gamma-1) + 0.5*rho*(u^2+v^2)

Where gamma = 1.4 for ideal air.

## 5. Boundary Conditions

### 5.1 Freestream / Inlet

The incoming flow is defined using freestream
density, velocity and pressure.

### 5.2 Airfoil Wall

No-penetration condition:

V . n = 0

Where V = (u,v) and n is the surface normal.

### 5.3 Outlet

Suitable downstream boundary conditions are
required to allow the flow to leave the domain.

### 5.4 Farfield

Freestream conditions are applied sufficiently
far from the airfoil.

## 6. PINN Application

The neural network predicts:

- Density (rho)
- Horizontal velocity (u)
- Vertical velocity (v)
- Pressure (p)

Automatic differentiation is used to calculate
the derivatives required by the Euler equations.

The equation residuals are incorporated into
the physics-based training loss.

## 7. Pending Mentor Confirmation

- Steady-state or unsteady flow
- Freestream Mach number
- Angle of attack
- Computational domain dimensions
- Exact outlet boundary formulation
- Reference CFD dataset requirements

## 8. Future Implementation

1. Generate NACA 0012 airfoil geometry.
2. Define computational domain.
3. Implement Euler equation residuals.
4. Define boundary condition losses.
5. Train the PINN model.
6. Evaluate predictions against reference data.
