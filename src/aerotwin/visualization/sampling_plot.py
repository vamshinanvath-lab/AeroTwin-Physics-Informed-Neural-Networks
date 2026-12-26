
import matplotlib.pyplot as plt


def plot_collocation_points(
    points,
    x_airfoil,
    y_upper,
    y_lower,
    domain,
    save_path=None,
    show=True,
):
    """
    Visualize collocation points across the fluid domain
    and near the NACA 0012 airfoil.
    """

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Full computational domain
    ax = axes[0]

    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=1,
        alpha=0.35,
        label="Fluid collocation points",
    )

    ax.fill_between(
        x_airfoil,
        y_lower,
        y_upper,
        color="black",
        label="Solid airfoil",
        zorder=3,
    )

    ax.set_xlim(domain.x_min, domain.x_max)
    ax.set_ylim(domain.y_min, domain.y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Full Computational Domain")
    ax.set_xlabel("x / chord")
    ax.set_ylabel("y / chord")
    ax.grid(True)
    ax.legend()

    # Zoomed airfoil region
    ax = axes[1]

    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=3,
        alpha=0.4,
        label="Fluid collocation points",
    )

    ax.fill_between(
        x_airfoil,
        y_lower,
        y_upper,
        color="black",
        label="Solid airfoil",
        zorder=3,
    )

    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.2, 0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Collocation Points Near Airfoil")
    ax.set_xlabel("x / chord")
    ax.set_ylabel("y / chord")
    ax.grid(True)
    ax.legend()

    fig.suptitle("AeroTwin: Collocation Point Distribution")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)
