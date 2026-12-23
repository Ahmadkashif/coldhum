# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`).

No audio and no dataset is committed. The build reads these datasets from the study-track workspace. The files in `p04_gradlab/outputs/` and the tables in `REPORT.md` are measurements made from them.

| Data | Source | Licence | Files derived from it |
|---|---|---|---|
| MIMII fan and pump recordings, 6 dB | Purohit et al., Hitachi, Ltd., https://zenodo.org/records/3384388 | CC BY-SA 4.0 | `machine_fan.*`, `machine_pump.*`, `beyond_*.json`, `demo.txt`, the machine rows of `faults.*` |
| Free Spoken Digit Dataset | Zohar Jackson and others, https://github.com/Jakobovski/free-spoken-digit-dataset | CC BY-SA 4.0 | `digits_*`, `parity_*`, `calibration*`, the digit rows of `faults.*`, part of `snr.*` |
| LibriSpeech dev-clean | Panayotov et al., https://www.openslr.org/12 | CC BY 4.0 | `snr.*`, through P3's benchmark |
| Speech Commands v0.02, background noise | Pete Warden, Google | CC BY 4.0 | `snr.*`, through P3's benchmark |

The clip-level scores in `machine_*.json`, the digit scores and the plots made from MIMII and FSDD are shared under CC BY-SA 4.0, the licence of their source.

The deck plays three short MIMII clips. They sit with the deck, outside this repo, and keep the CC BY-SA 4.0 licence.
