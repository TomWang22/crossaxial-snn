# PAMAP2 raw data

Place the extracted UCI PAMAP2 release here:

```text
data/raw/pamap2/PAMAP2_Dataset/Protocol/subject101.dat
...
data/raw/pamap2/PAMAP2_Dataset/Optional/...
```

Setup from the downloaded UCI zip:

```bash
python scripts/setup_pamap2.py
```

Default zip path: `~/Downloads/pamap2+physical+activity+monitoring (1).zip`.

Large `.dat` files are gitignored. Do not commit the raw archive.
