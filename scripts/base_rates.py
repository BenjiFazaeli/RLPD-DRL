"""Reports failure base rates of the offline datasets.

Loads each task's offline data, applies the failure predicates, and
prints the fraction of failed states and positive horizon labels, so
tasks with enough failure signal can be chosen for the lam sweep.
"""


def main() -> None:
    """Computes and prints base rates for the configured tasks."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
