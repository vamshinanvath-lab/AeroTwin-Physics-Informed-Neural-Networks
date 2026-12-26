
import matplotlib.pyplot as plt
import numpy as np


def plot_computational_domain(
    x,
    y_upper,
    y_lower,
    domain,
    save_path=None,
):
    """
    Visualize the computational domain and NACA 0012 airfoil.
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full computational domain
    ax = axes[0]

    ax.plot(
        [domain.x_min, domain.x_max, domain.x_max,
         domain.x_min, domain.x_min],
        [domain.y_min, domain.y_min, domain.y_max,
         domain.y_max, domain.y_min],
        "k--",
        label="Computational boundary",
    )

    ax.fill_between(
        x, y_upper, y_lower,
        color="steelblue",
        label="NACA 0012 airfoil",
    )

    ax.axvline(domain.x_min, linestyle=":", label="Inlet")
    ax.axvline(domain.x_max, linestyle="-.", label="Outlet")
    ax.axhline(domain.y_min, linestyle=":", label="Lower farfield")
    ax.axhline(domain.y_max, linestyle=":", label="Upper farfield")

    ax.set_title("Complete Computational Domain")
    ax.set_xlabel("x / chord")
    ax.set_ylabel("y / chord")

# Explicitly display the complete computational domain
    ax.set_xlim(domain.x_min - 0.5, domain.x_max + 0.5)
    ax.set_ylim(domain.y_min - 0.5, domain.y_max + 0.5)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend(fontsize=8)

    # Zoomed airfoil
    ax = axes[1]

    ax.fill_between(
        x, y_upper, y_lower,
        color="steelblue",
        label="NACA 0012",
    )

    ax.axhline(0, linestyle="--", label="Chord line")
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.2, 0.2)

    ax.set_title("Airfoil Detail")
    ax.set_xlabel("x / chord")
    ax.set_ylabel("y / chord")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

    fig.suptitle("AeroTwin: Computational Domain")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
