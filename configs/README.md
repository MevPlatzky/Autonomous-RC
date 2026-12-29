# Settings

Every number that can be tuned is in these files; the code holds none of its own. One file is one complete driving version.

| File | Use it for |
|---|---|
| `config.live_v6.yaml` | **the default**, the version recommended for a real drive |
| `config.live_v7.yaml`, `config.live_v8.yaml` | faster experiments, less steady on the real car |
| `config.live_v5.yaml` and older | earlier versions, kept so that old recordings can still be analysed |
| `config.tuned.yaml` | result of the automatic tuner |
| `config.yaml` | the starting point: hardware checks, and the base of the tuner |

The comment at the top of each file says what changed and why. [How the versions compare](../docs/guide.md#6-web-cockpit-pc-and-phone)

```powershell
python scripts/run_web.py --config configs/config.live_v7.yaml
```
