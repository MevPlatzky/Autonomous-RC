# Moving to the New Computer

## Steps

1. Install Python 3.13 (tick *Add to PATH*), Git and the current NVIDIA driver.
2. `git clone` the repository and switch to the branch `final-project/city-driving`.
3. In the repository folder run

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_pc.ps1 -Gpu
   ```

   It makes a `.venv`, installs everything and measures the computer. Without `-Gpu` it leaves out PyTorch and YOLO, which only the sign detector needs.
4. Turn off the usage reports of the detector package: `yolo settings sync=False`.
5. Copy what git does not carry (sizes on the old computer, 27 December 2026):

   | Folder | Size | Needed for |
   |---|---|---|
   | `runs/` | 3.8 GB | the films of the real car: replays and backgrounds for training pictures |
   | `assets/` | 341 MB | own films and pictures |
   | `reference/` | 326 MB | course repository and example films; without them some integration tests are skipped |
   | `%USERPROFILE%\.claude\projects\c--dev-ex4-autonomous-rc\memory\` | small | what Claude remembers about the project; the folder name follows the path of the repository |

6. Check: `python -m pytest -q`, then `python scripts/check_pc.py --yolo yolo26n.pt`.

An RTX 50 card needs a PyTorch built for CUDA 12.8 or newer; the script takes CUDA 13.2. With an older build PyTorch installs, but cannot use the card.
`check_pc.py` runs a small sum on the card, so this shows at once.

## Which Part Runs Where

One picture lasts 40 ms. Times per picture on the old laptop (i7-8650U), 1280x720, from `check_pc.py`:

| Part | Runs on | Old laptop | Rule |
|---|---|---|---|
| Lane detection and steering | processor, main thread | 5.0 ms | nothing may delay it |
| Motion from the pictures | processor, main thread | 7.9 ms | only for the map, parking and junctions |
| Drawing and recording | processor, after the command was sent | 3.6 ms | never before sending |
| Signs, people, cars (YOLO) | graphics card, own thread (`AsyncSensor`) | not measured | always the newest picture, never waited for |
| Planning a way for the learned map | processor, own thread | 60-190 ms | in the background |
| Tuning and scenario runs | processor, one process per core | 15.8 x real time | not while the real car drives |

**The lane code does not get faster by moving it to the graphics card.** It takes 5 of 40 ms, and copying each picture to the card and back would
cost part of what is gained. Most of the delay of 0.17 s comes from the camera, the video coding and the Wi-Fi, which a new computer does not change.
What the new computer adds is the neural detector, faster training, and more simulations at the same time.

A result of the detector arrives some pictures late. Every sighting carries the time of its picture, and the driver subtracts the way driven since then.
