# Releasing tt-fluid

CI runs on CPU runners, so it cannot see the device. Before tagging a release, on a machine with a free Blackhole card:

```bash
python scripts/release_gate.py
```

It runs each device leg (today: the stock cavity case to t = 0.5 on one chip) and compares the fields the device
writes with OpenFOAM v2412, using the same reference and tolerance as the CPU test. Every leg must print PASS; a FAIL blocks the release.
`python scripts/release_gate.py --break` runs the same legs with the old-time term dropped from the time derivative and must FAIL, which shows the
gate can still catch one.
