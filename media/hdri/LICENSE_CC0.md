# Photographed HDRI Environment Maps — CC0 1.0 Public Domain Attribution

All `.hdr` Radiance RGBE equirectangular environment maps in this directory are
**real photographed unclipped HDRIs** sourced from [Poly Haven](https://polyhaven.com/hdris)
and dedicated to the public domain under the **Creative Commons Zero (CC0 1.0 Universal)** license:

- License Deed: <https://creativecommons.org/publicdomain/zero/1.0/>
- Offline Three.js Loader: `vendor/RGBELoader.js` -> `THREE.PMREMGenerator` (zero external CDN URLs)
- Per-File Repo Cap: `<= 1.40 MiB` (`1,468,006` bytes)

## Included Environment Maps

| File | Poly Haven Asset | Role | Photographers | EVs | Resolution | Size | SHA-256 (prefix) |
|---|---|---|---|---:|---|---:|---|
| `kloppenheim_06_puresky_1k.hdr` | [Kloppenheim 06 (Pure Sky)](https://polyhaven.com/a/kloppenheim_06_puresky) | `outdoor_golden_sky` | Greg Zaal, Jarod Guest | 12 | `1024x512` | 1.119 MiB (1,173,154 B) | `206c67e3a1b99228` |
| `cyclorama_hard_light_1k.hdr` | [Cyclorama Hard Light](https://polyhaven.com/a/cyclorama_hard_light) | `studio_showroom_cyclorama` | Sergej Majboroda | 26 | `1024x512` | 1.344 MiB (1,409,707 B) | `fbb6e0605eb9b361` |

## Verification & Provenance

Each file is verified by `asset_lake/forza_10mb_asset_lake.py` to confirm:
1. Authentic Radiance header (`#?RADIANCE` and `FORMAT=32-bit_rle_rgbe`).
2. Exact MD5 checksum match against `https://api.polyhaven.com/files/<asset_id>`.
3. File size strictly `<= 1.40 MiB` so Git repositories remain lightweight while higher-resolution 2K/4K/8K HDRIs cache outside Git in `~/.cache/teleion-asset-lake/`.
