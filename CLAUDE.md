@AGENTS.md

## Commands (run from repo root)
- Tests: `python -m pytest -q`
- One 60s benchmark: `python scripts/run_simulator.py --config config.tuned.yaml --track pink_70x100 --direction cw --duration 60 --no-previews`
- Full benchmark: all 4 primary tracks in both `cw` and `ccw`; run up to 4 processes in parallel.
- Live car, no motion: `python scripts/run_live.py --config config.tuned.yaml --dry-run`

## Hard rules
- Never modify, delete or commit anything under `reference/` or `runs/`.
- Never commit images, videos or recordings.
- Neutral is `113/128` (steering trim / throttle), never `128/128`.
- Live loop order: read -> detect -> PID -> send_command, then overlay and recording.
- Do not filter markings by HSV saturation: black ink on pink is highly saturated.
- Never start the real car without the user present and explicitly asking.
