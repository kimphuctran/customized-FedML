"""Migration entry point for FATRAF 2.0; see the root README.

The former MQTT/HTTP FATRAF workflow is no longer supported.
Use the documented artifact-exchange protocol; legacy arguments are incompatible.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fatraf.__main__ import main

if __name__ == "__main__":
    sys.argv.insert(1, "client-update")
    main()
