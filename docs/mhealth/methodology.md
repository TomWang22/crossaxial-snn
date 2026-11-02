# MHEALTH methodology (Sergey track)

**Scaffold only.** Raw data are not present under `data/raw/mhealth/`.

Exclusive track locations:

- Raw: `data/raw/mhealth/`
- Config: `configs/mhealth/`
- Docs: `docs/mhealth/`
- Outputs: `outputs/mhealth/{verification,experiments}/`

The intended design **imports** the shared package (does not copy it):

- trajectory encoder (`G_MAX=2.5`)
- occupancy framing
- shared-Conv three-plane SNN
- spike metrics and three-panel GIF tools
- `crossaxial_snn.paths` for output isolation from PAMAP2 / UCI

No MHEALTH windows, scores, GIFs, or training runs have been executed.
See `configs/mhealth/scaffold.yaml`, `src/crossaxial_snn/datasets/mhealth.py`,
and `scripts/mhealth_status.py`.
