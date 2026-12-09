"""
Entry point: ``python -m consensus [pow|pos|gossip] [options]``
"""

import sys
from consensus.cli import run_pow_demo, run_pos_demo, run_gossip_demo


def main():
    args = sys.argv[1:]

    if not args or args[0] == "all":
        run_pow_demo(blocks=20, workers=1)
        print()
        run_pos_demo()
        print()
        run_gossip_demo()
    elif args[0] == "pow":
        blocks = 20
        workers = 1
        for i, a in enumerate(args[1:], 1):
            if a == "--blocks" and i < len(args):
                blocks = int(args[i + 1]) if i + 1 < len(args) + 1 else 20
            if a == "--workers" and i < len(args):
                workers = int(args[i + 1]) if i + 1 < len(args) + 1 else 1
        # Simple arg parsing
        for i in range(1, len(args)):
            if args[i] == "--blocks" and i + 1 < len(args):
                blocks = int(args[i + 1])
            elif args[i] == "--workers" and i + 1 < len(args):
                workers = int(args[i + 1])
        run_pow_demo(blocks=blocks, workers=workers)
    elif args[0] == "pos":
        run_pos_demo()
    elif args[0] == "gossip":
        nodes = 8
        seed = 42
        for i in range(1, len(args)):
            if args[i] == "--nodes" and i + 1 < len(args):
                nodes = int(args[i + 1])
            elif args[i] == "--seed" and i + 1 < len(args):
                seed = int(args[i + 1])
        run_gossip_demo(nodes=nodes, seed=seed)
    else:
        print(f"Unknown command: {args[0]}")
        print("Usage: python -m consensus [all|pow|pos|gossip]")
        sys.exit(1)


if __name__ == "__main__":
    main()
