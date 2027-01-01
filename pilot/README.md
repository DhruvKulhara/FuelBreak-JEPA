# Pilot experiments (Dec 29, 2026)

Quick checks, not final results. Run from inside `pilot/`.

- `make_tables.py`, then `score_cap.py test 300 fast`: box baselines against the simulator planner on the original task.
- `unknown_ignition.py 12`: a harder task with an unknown ignition point, smooth hills and mixed fuels. Its spread rules are simplified and are NOT an exact copy of SimFire.
- `headroom.py`: how far simulator search can improve on a centre cross in that harder task.
