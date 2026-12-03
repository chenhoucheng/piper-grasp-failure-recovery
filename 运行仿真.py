"""Run the local MuJoCo scenario suite, or verify the archived results."""
import sys

from simulation_hub.unified_runner import main


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
