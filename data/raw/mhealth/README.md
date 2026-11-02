# MHEALTH raw data (Sergey track)

Place the MHEALTH dataset files here.

This repository currently has **no MHEALTH recordings**. The loader in
`src/crossaxial_snn/datasets/mhealth.py` is a scaffold that raises a clear
error until files are present.

Expected once installed: subject recording files (`.log` or `.txt`) under this
directory or a documented subdirectory. Shared encoder / shared-Conv SNN code
is reused from `crossaxial_snn` — do not copy those modules into an MHEALTH
tree.

No MHEALTH windows, scores, GIFs, or training runs are claimed until real data
are dropped in and a protocol is written.
