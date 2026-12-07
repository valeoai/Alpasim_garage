# Put first on the PYTHONPATH of AlpaSim's runtime by lib/run_alpasim_local.py when ROUTE_FIX is set, so that every
# process of the runtime (its spawned workers too) installs the route fix of alpasim_route_fix.py beside this file.
import os
import sys

if os.environ.get("ALPASIM_ROUTE_FIX", "") not in ("", "none"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import alpasim_route_fix

    alpasim_route_fix.install_on_import()
