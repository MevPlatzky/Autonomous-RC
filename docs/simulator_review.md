# FPV Simulator Technical Review

Comparison of candidate FPV RC simulation platforms against Ex4 constraints (`70x100 cm` white/pink poster boards, barrel FOV at `~25.3 FPS`, headless tuning speed on Windows CPU, and zero-drift `CarBackend` integration):

| Criterion | Gazebo | Webots | Unity (DonkeySim) | Custom Python + OpenCV + NumPy |
|-----------|--------|--------|-------------------|--------------------------------|
| **70x100 cm FPV Fidelity** | High (full 3D meshes), heavy lighting setup | High, requires world/texture authoring | High (shaders & shadows), slow scene rebuilds | **Good & exact**: calibrated planar homography, barrel LUT, exact board colors, lighting/shadow jitter |
| **Headless Benchmark Speed** | Low–Medium (heavy process/IPC, slow startup) | Medium (GPU/CPU overhead per instance) | Low–Medium (Unity runtime IPC bottleneck) | **Very High** (in-process NumPy/OpenCV, `>100 FPS` at `640x360` CPU) |
| **Setup & KISS (Windows)** | Poor (Linux-first, ROS/WSL2 friction) | Moderate (external installer, C++/Python bindings) | Moderate–Poor (large binary, Unity editor for tracks) | **Excellent** (zero new dependencies; runs inside existing Python venv) |
| **`CarBackend` Integration** | Network/ROS bridge needed | Controller process wrapper needed | WebSocket/SocketIO server bridge | **Direct** (`SimulatorBackend(CarBackend)` runs unmodified `AutonomousPipeline`) |
| **Track-Color Agnosticism** | Manual SDF material edits | Manual VRML/PROTO edits | Unity Editor asset edits | **Instant** (procedural `white_board`, `pink_board`, `dark_mat` + optional `track_image_path`) |

## Selection
We select the **Custom Python + OpenCV + NumPy 3D Perspective Simulator** (`src/autonomous_rc/simulation/`). It models the verified Phase 1 camera geometry (no horizontal mirror, bottom 40–45% road view, optional wide-angle barrel distortion, `~25.3 FPS`), real hardware imperfections (asymmetric steering, throttle deadzone `min_effective_byte`, command latency, frame drops), and deterministic domain randomization — while running entirely in-process on Windows CPU fast enough for headless benchmarking and automated PID tuning with zero code changes to `AutonomousPipeline`.

## What the Choice Delivered (27 December 2026)
- **Real boards:** the simulator drives on straightened photos of the four course boards (`sim_tracks.yaml`). The photos are not in the repository; without them the built-in synthetic dark track is available.
- **Speed:** a 60 s benchmark run takes about 13 to 50 s on the laptop with three runs in parallel (1.2 to 4.8 times real time).
- **Match with the real car:** version 6 drove about 5.4 laps on board 4 on the real car and 5.3 in the simulator; on the long white board 5.5 against 6.7. The car model (speed per throttle byte, turning radius, delay, trim) was measured on the real car and refined with films from above.
- **Used for:** the parameter search, the benchmark ([training_and_benchmark.md](training_and_benchmark.md)), and practising a race in the web page without a car.

**Limits:** no wheel slip, no uneven floor, no Wi-Fi interference, and the room around the board is only a plain background. A good simulator result is a reason to try a version on the real car, not a proof.
