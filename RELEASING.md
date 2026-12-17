# Releasing tt-fluid

CI runs on CPU runners, so it cannot see the device. Before tagging a release, on a machine with a free Blackhole card:

```bash
python scripts/release_gate.py
```

It runs each device leg (today: the cavity case on one chip) and compares the device against the CPU emulator
([docs/accuracy.md](docs/accuracy.md), section 2). Every leg must print PASS; a FAIL blocks the release.
`python scripts/release_gate.py --break` runs the same legs with a known device fault and must FAIL, which shows the
gate can still catch one.
