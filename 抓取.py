"""Replay the four grasp cases, or run the same cases in MuJoCo."""
import argparse

from simulation_hub.unified_runner import main as run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode')
    choices = ('normal', 'empty', 'slip', 'misplaced', 'all')
    replay = commands.add_parser('replay', help='核验归档的抓取与恢复序列')
    replay.add_argument('--case', choices=choices, default='all')
    simulate = commands.add_parser('simulate', help='运行 MuJoCo 抓取仿真')
    simulate.add_argument('--case', choices=choices, default='normal')
    simulate.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    command = 'replay'
    if args.mode == 'simulate':
        command = 'probe' if args.probe else 'run'
    case = getattr(args, 'case', 'all')
    selection = ['--group', 'core4'] if case == 'all' else ['--case', case]
    if command == 'probe' and case == 'all':
        selection = ['--case', 'normal', 'empty', 'slip', 'misplaced']
    return run_suite([command, *selection])


if __name__ == '__main__':
    raise SystemExit(main())
