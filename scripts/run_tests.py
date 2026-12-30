import argparse
import re
import subprocess
import sys
from pathlib import Path

BACKENDS = ["vulkan"]
ROOT_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Runs the tests. All tests are run if no arguments are provided."
    )
    parser.add_argument("-u", "--unit", action="store_true", help="only run the unit tests")
    parser.add_argument("-c", "--cov", action="store_true", help="only run the code coverage")
    for backend in BACKENDS:
        parser.add_argument(
            f"--{backend}",
            action="append_const",
            const=backend,
            dest="backends",
            help=f"only run the {backend} tests, can be combined with other backends",
        )
    parser.add_argument(
        "--test",
        nargs="+",
        action="extend",
        metavar="TEST_NAME",
        help="only run the tests with the provided names",
    )
    args = parser.parse_args()

    command = ["cargo", "llvm-cov", "nextest"] if args.cov else ["cargo", "nextest", "run"]
    command.append("--all-features")
    if args.unit:
        command.append("--lib")
    for backend in args.backends or []:
        command += ["--test", backend]
    if args.test:
        # Test names are prefixed with the module path (unit tests) or the backend version
        # (integration tests).
        names = "|".join(re.escape(name) for name in args.test)
        command += ["-E", f"test(/(^|::| )({names})$/)"]

    sys.exit(subprocess.run(command, cwd=ROOT_DIR).returncode)
