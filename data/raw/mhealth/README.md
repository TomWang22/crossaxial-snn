# MHEALTH raw data (Sergey track)

Place the MHEALTH dataset files here.

Recordings remain local and are excluded from Git. The raw loader is in
`src/crossaxial_snn/datasets/mhealth.py`.

Expected files are `mHealth_subject1.log` through `mHealth_subject10.log`
under this directory or `MHEALTHDATASET/`. Shared encoder / shared-Conv SNN code
is reused from `crossaxial_snn` — do not copy those modules into an MHEALTH
tree.

Run `python scripts/mhealth_status.py --inventory` from the repository root
to check all ten participants. See `docs/mhealth/methodology.md` for the
raw right-forearm 50 Hz window protocol and `docs/mhealth/results.md` for
the verified inventory and participant-held-out development scores.
