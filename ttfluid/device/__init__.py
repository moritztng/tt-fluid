# `ttfluid run` runs run_mesh.py in its own process (runpy) and sets IN_CLI: a finished run then returns to the cli,
# which still has its summary, receipt and --json envelope to write, instead of leaving through os._exit.
IN_CLI = False
