"""Challenge the two-anchor rule on shared, unequal and measured offsets."""

from . import challenge
from .motion_experiment import fields_for

ARMS = ("spring", "released", "paired", "regularized", "half_motion", "guarded", "split")
SIZES = {"joint": 80, "transfer": 80, "variable": 80, "uniform": 40, "S4": 40}


FIRST_SEED = 171000


def fields(folder):
    for i, j, y, x, errors, _ in fields_for(folder, True, "S4"):
        yield ("S4", i, j), (y, x, *errors)


def jobs(folder):
    return challenge.jobs(dict(fields(folder)), challenge.keys(SIZES, ARMS, FIRST_SEED))


def analyze(records):
    result = challenge.summarize(records, SIZES, ARMS, FIRST_SEED, "split")

    def difference(group, comparator, key="timing_ms"):
        table = result[group]["metrics"]
        return table["split"][key] - table[comparator][key]

    checks = {
        "transfer": result["transfer"]["effects"]["guarded"]["interval"][0] > 0
        and difference("transfer", "guarded") <= -20,
        "variable": result["variable"]["effects"]["guarded"]["interval"][0] > 0,
        "joint": difference("joint", "paired") <= 15,
        "S4": difference("S4", "spring") <= 10,
        "waveform": all(difference(k, "guarded", "mae_n") <= 0.005 for k in SIZES if k != "uniform"),
    }
    result.update(criteria=checks, passed=all(checks.values()))
    return result


if __name__ == "__main__":
    challenge.run_cli(__doc__, analyze, jobs)
