import sys

from src.training.cli import main

# The guard matters on Windows: data loader workers are spawned and re-import
# this module, and without it each of them would start a training run
if __name__ == "__main__":
    sys.exit(main())
