"""
AeroTwin-TB01: Parametric gas turbine blade design parameters.
All dimensions are in millimetres and angles are in degrees.
"""

BLADE_NAME = "AeroTwin-TB01"

# Overall dimensions
BLADE_HEIGHT = 100.0

# Chord dimensions
ROOT_CHORD = 55.0
TIP_CHORD = 35.0

# Maximum airfoil thickness
ROOT_THICKNESS = 12.0
TIP_THICKNESS = 7.0

# Twist distribution
ROOT_TWIST = 0.0
TIP_TWIST = 25.0

# Airfoil section configuration
SECTION_COUNT = 7
AIRFOIL_POINTS = 80

# Initial airfoil profile: NACA 4412
AIRFOIL_CAMBER = 0.04
AIRFOIL_CAMBER_POSITION = 0.40
AIRFOIL_MAX_THICKNESS = 0.12
