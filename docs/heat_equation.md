# AeroTwin: Heat Equation and Mathematical Model

## 1. Project Objective

Develop a Physics-Informed Neural Network (PINN) to predict the temperature distribution in a turbine blade using spatial coordinates and time.

The model will learn a temperature function while incorporating the governing heat equation into its training process.

## 2. Input and Output Variables

**Inputs:**
- `x`: Spatial coordinate in the x direction (m)
- `y`: Spatial coordinate in the y direction (m)
- `z`: Spatial coordinate in the z direction (m)
- `t`: Time (s)

**Output:**
- `T`: Predicted temperature (K)

The neural network accepts four input variables and predicts one temperature value.

## 3. Governing Heat Equation

For a three-dimensional solid with constant, isotropic thermal conductivity:

![alt text](image-2.png)

Where:

- `rho`: Material density (kg/m³)
- `cp`: Specific heat capacity (J/(kg·K))
- `k`: Thermal conductivity (W/(m·K))
- `T`: Temperature (K)
- `Q`: Volumetric heat generation (W/m³)
- `t`: Time (s)

This equation describes transient heat conduction in a solid.

### 3.1 Two-Dimensional Transient Heat Equation

For a two-dimensional solid with constant, isotropic thermal conductivity:

![alt text](image.png)

Where:
- `x`: Spatial coordinate in the x direction (m)
- `y`: Spatial coordinate in the y direction (m)
- `t`: Time (s)
- `T`: Temperature (K)

This formulation considers heat conduction along two spatial dimensions, x and y, while excluding variation in the z direction.

**Note:** The current AeroTwin implementation uses the three-dimensional formulation with inputs x, y, z and t. The two-dimensional equation is included as a mathematical reference, not as a second implemented model.

## 4. PINN Temperature Function

The neural network represents the temperature function:

The implemented PyTorch network is located at:

`src/aerotwin/models/temperature_pinn.py`

Current architecture:

- Input dimension: 4
- Hidden layers: 5
- Neurons per hidden layer: 64
- Activation function: Tanh
- Output dimension: 1
- Weight initialization: Xavier normal
- Bias initialization: Zeros

The network is a baseline architecture and has not yet been trained.

## 5. Physics Residual

The governing equation is rearranged to calculate the physics residual:

![alt text](image-1.png)
## 6. PyTorch Autograd Implementation

The physics residual is implemented in:

`src/aerotwin/physics/heat_equation.py`

Function:

`heat_equation_residual(model, coordinates, rho, cp, k, Q=0.0)`

The implementation performs these operations:

1. Receives coordinates in the shape `(N, 4)`.
2. Predicts temperature using the neural network.
3. Uses `torch.autograd.grad()` to calculate the first derivatives.
4. Extracts the time derivative.
5. Calculates the second derivatives with respect to x, y and z.
6. Adds the three spatial second derivatives to obtain the Laplacian.
7. Substitutes the derivatives into the governing heat equation.
8. Returns the physics residual.

The `create_graph=True` option allows higher-order derivatives and gradient propagation through the residual during training.

## 7. Current Mathematical Assumptions

The current implementation assumes:

- Constant material density.
- Constant specific heat capacity.
- Constant and isotropic thermal conductivity.
- A volumetric heat source represented by Q.
- Three-dimensional heat conduction.
- Consistent physical units for all inputs and parameters.

The current residual function checks that the coordinate tensor has four columns and that density, specific heat capacity and conductivity are positive.

These assumptions may need refinement when actual turbine blade material properties and operating conditions become available.

## 8. Testing and Verification

The following tests have been implemented:

### Test 1: Analytical Heat Equation Residual

A known analytical temperature function is used to verify the derivative calculations and residual.

The test checks:
- Residual output shape.
- Finite residual values.
- Agreement with the expected analytical residual.

### Test 2: Invalid Coordinate Shape

Checks that the function raises a `ValueError` when coordinates do not have the required four input columns.

### Test 3: Temperature PINN Physics Integration

Checks:
- Temperature network integration with the residual function.
- Residual output shape.
- Finite physics loss.
- Backpropagation through the physics loss.
- Availability of model parameter gradients.

**Latest test result:**

- `test_heat_equation_residual`: PASSED
- `test_invalid_coordinate_shape`: PASSED
- `test_temperature_pinn_physics_residual`: PASSED

Total: 3 tests passed.

These tests verify the implementation and its differentiability. They do not establish that a trained model accurately predicts real turbine blade temperatures.
## 9. Pending Project Parameters

The official project document does not specify:

- Turbine blade material.
- Material density.
- Specific heat capacity.
- Thermal conductivity.
- Internal heat generation.
- Initial temperature.
- Boundary temperatures or heat fluxes.
- Simulation duration.
- Exact 2D or 3D geometry and dataset.

These parameters must be confirmed with the mentor or established as clearly documented assumptions before physical simulation.

## 10. Remaining Implementation Work

- Confirm the required geometry and simulation dimensions.
- Obtain or establish material properties and thermal boundary conditions.
- Generate collocation points for physics-based training.
- Integrate DeepXDE as specified in the project plan.
- Implement initial and boundary condition losses.
- Combine physics loss with available temperature data loss.
- Train and evaluate the PINN.
- Validate predictions in regions without sensor measurements.
- Connect predicted temperature values to the React and Three.js dashboard.

## 11. Week 1 Target

- Understand the governing heat equation.
- Build a basic PyTorch temperature prediction network.
- Prepare the mathematical foundation for PINN implementation.
- Develop the initial React and Three.js turbine blade visualization.

**Current status:** The baseline temperature network, heat-equation residual, initial tests and dashboard prototype have been implemented. Model training and physical validation remain pending.

## Weighted-Loss Training Experiment

Two DeepXDE PINN models were evaluated using the same 2,000 randomly sampled unseen points and the analytical heat-equation solution.

### Training configuration

- Optimizer: Adam
- Learning rate: 0.001
- Iterations: 1,000
- Original loss weights: Default equal weighting
- Weighted loss configuration: [1.0, 10.0, 10.0]

### Evaluation results

| Metric | Original Model | Weighted Model |
|---|---:|---:|
| MAE | 0.04840145 | 0.03046718 |
| RMSE | 0.06640857 | 0.03990680 |
| Relative L2 Error | 0.39452518 | 0.23708140 |
| Maximum Absolute Error | 0.40904308 | 0.19048501 |

The weighted-loss model achieved approximately 39.9% lower relative L2 error than the original model.

### Conclusion

Increasing the initial-condition and boundary-condition loss weights improved prediction accuracy on the unseen evaluation dataset. Further training and physics-residual validation are required.

**Note:** These are demonstration results using a normalized cuboidal domain and assumed thermal parameters, not experimental results from an actual turbine blade.


## PDE Residual Comparison: Original vs Weighted Model

Both trained models were evaluated at the same 2,000 unseen space-time coordinates.

### Results

| Metric | Original Model | Weighted Model |
|---|---:|---:|
| Mean Absolute PDE Residual | 0.022019 | 0.078819 |
| RMSE PDE Residual | 0.029022 | 0.104483 |
| Maximum Absolute PDE Residual | 0.140158 | 0.916018 |
| Relative L2 Prediction Error | 0.394525 | 0.237081 |

### Interpretation

The weighted model achieved better temperature prediction accuracy but produced a larger PDE residual.

The original model showed better physics consistency at the evaluated unseen points.

This demonstrates a trade-off between prediction accuracy and physics consistency. Further loss-weight tuning and training experiments are required.

### Conclusion

A PINN should be evaluated using both prediction error and PDE residual. A lower prediction error alone is not sufficient to establish that the model satisfies the governing physical equation.

## Three-Model Loss Weight Experiment

Three PINN configurations were trained for 1,000 iterations and evaluated using identical unseen-point datasets.

### Loss configurations

| Model | PDE Weight | Initial Condition | Boundary Condition |
|---|---:|---:|---:|
| Original | 1.0 | 1.0 | 1.0 |
| Weighted | 1.0 | 10.0 | 10.0 |
| Balanced | 1.0 | 3.0 | 3.0 |

### Temperature prediction results

| Model | MAE | RMSE | Relative L2 |
|---|---:|---:|---:|
| Original | 0.048401 | 0.066409 | 0.394525 |
| Weighted | 0.030467 | 0.039907 | 0.237081 |
| Balanced | 0.048073 | 0.067024 | 0.398183 |

### PDE residual results

| Model | Mean Absolute Residual | RMSE Residual | Maximum Absolute Residual |
|---|---:|---:|---:|
| Original | 0.022019 | 0.029022 | 0.140158 |
| Weighted | 0.078819 | 0.104483 | 0.916018 |
| Balanced | 0.049191 | 0.064568 | 0.299401 |

### Discussion

The weighted model achieved the lowest temperature prediction error, while the original model achieved the lowest PDE residual.

The balanced model produced intermediate PDE residual values but did not improve temperature prediction accuracy.

These results demonstrate a trade-off between temperature prediction accuracy and physics consistency. Loss-weight selection should consider both metrics.

### Experimental limitations

- The domain is a normalized cuboid, not an actual turbine-blade CAD geometry.
- Thermal properties are demonstration values.
- Evaluation uses an analytical reference solution, not experimental turbine data.
- Results represent individual training runs; multiple random-seed experiments are needed to establish robust conclusions.
