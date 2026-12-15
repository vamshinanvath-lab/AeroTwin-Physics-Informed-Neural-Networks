
import matplotlib.pyplot as plt
import numpy as np


def plot_airfoil(x, y_upper, y_lower, save_path=None):
    """
    Plot the upper and lower surfaces of an airfoil.

    Parameters
    ----------
    x : numpy.ndarray
        Chordwise coordinates.
    y_upper : numpy.ndarray
        Upper surface coordinates.
    y_lower : numpy.ndarray
        Lower surface coordinates.
    save_path : str, optional
        File path to save the plot.
    """

    plt.figure(figsize=(12, 5))

    plt.plot(x, y_upper, label="Upper surface")
    plt.plot(x, y_lower, label="Lower surface")

    plt.plot(x, np.zeros_like(x), "--", label="Chord line")

    plt.xlabel("Chordwise position (m)")
    plt.ylabel("Vertical position (m)")
    plt.title("NACA 0012 Airfoil Geometry")

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
