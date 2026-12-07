"""Build the results tables and plots from saved curves and scores."""

from rocket_landing.reporting import plot_outcomes, plot_training_curves, write_tables


def main() -> None:
    print(write_tables())
    plot_training_curves()
    plot_outcomes()


if __name__ == "__main__":
    main()
