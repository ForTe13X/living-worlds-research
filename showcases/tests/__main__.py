# SPDX-License-Identifier: MIT
"""Run quick checks while editing. Standard unittest discovery still runs everything."""

import argparse
import sys
import unittest
from pathlib import Path

AREAS = {
    "portrait": ("atelier", "portrait"),
    "avatar": ("muse",),
    "films": ("basalt", "cartomancy", "courier", "crosswind", "parterre", "passante", "poste"),
    "motion": ("cinema", "motion", "park"),
    "delivery": ("gallery", "houdini", "media", "pipelines", "reprint"),
    "workers": ("gpu_lock", "render_job"),
}


class Checks(unittest.TestLoader):
    def __init__(self, review):
        super().__init__()
        self.review = review

    def getTestCaseNames(self, case):
        names = super().getTestCaseNames(case)
        if self.review is None:
            return names
        return [
            name
            for name in names
            if (getattr(case, "review", False) or getattr(getattr(case, name), "review", False))
            == self.review
        ]


def checks(area="all", review=False, *, patterns=()):
    areas = [area] if isinstance(area, str) else area
    if not areas or "all" in areas:
        prefixes = [""]
    else:
        prefixes = dict.fromkeys(prefix for group in areas for prefix in AREAS[group])
    loader = Checks(review)
    if patterns:
        loader.testNamePatterns = [p if "*" in p else f"*{p}*" for p in patterns]
    root = str(Path(__file__).parent)
    return unittest.TestSuite(loader.discover(root, pattern=f"test_{prefix}*.py") for prefix in prefixes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area", choices=["all", *AREAS], default="all", nargs="*")
    parser.add_argument(
        "-k", action="append", help="Select test names by substring or wildcard, as in unittest"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true", help="Run both groups together")
    group.add_argument("--review", action="store_true", help="Run only the deferred checks")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    areas = ["all"] if "all" in args.area else list(dict.fromkeys(args.area))
    suite = checks(areas, None if args.full else args.review, patterns=args.k)
    if not suite.countTestCases():
        parser.error("Selection contained no tests")
    label = "full" if args.full else "review" if args.review else "quick"
    print(f"{', '.join(areas)} / {label}", flush=True)
    result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1, buffer=True).run(suite)
    return int(not result.wasSuccessful())


if __name__ == "__main__":
    sys.exit(main())
