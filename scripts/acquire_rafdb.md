# Acquiring RAF-DB

RAF-DB (Real-world Affective Faces Database) must be downloaded manually because
it requires a completed license agreement.  Follow the steps below.

## 1. Request access

1. Visit the official RAF-DB page: <http://www.whdeng.cn/raf/model1.html>
2. Scroll to the **Download** section.
3. Fill in the registration/license form with your institutional e-mail address.
4. Submit the form and wait for the download link to arrive by e-mail (usually
   within 1–3 business days).

## 2. Download the archive

The e-mail will contain a link to a `.zip` or `.rar` archive.  Download it and
verify the file integrity with the checksum provided (if any).

## 3. Extract and place under `data/raw/`

Extract the archive so that the directory tree matches the layout expected by
the project:

```
data/raw/RAF-DB/
    EmoLabel/
        list_patition_lable.txt
    Image/
        aligned/
            train_00001_aligned.jpg
            train_00002_aligned.jpg
            ...
            test_0001_aligned.jpg
            test_0002_aligned.jpg
            ...
        original/
            ...   (not used by this project)
```

> **Note:** The label file is named `list_patition_lable.txt` – this is a typo
> shipped with the original dataset.  Do **not** rename it.

## 4. Verify the download

Run the preprocessing script in dry-run mode (no `--detector` flag) to check
that all images and labels can be read:

```bash
python scripts/preprocess_rafdb.py \
    --config configs/data/rafdb_binary.yaml \
    --split train
```

You should see output similar to:

```
Loaded 15339 label entries from RAF-DB.

Processing split: train
  train: copied 11271 images, skipped 1290
    happy: 4772
    upset: 4567
    neutral: 1932
```

## 5. Run the full preprocessing pipeline

Once verified, process both splits:

```bash
python scripts/preprocess_rafdb.py \
    --config configs/data/rafdb_binary.yaml
```

Processed images will be organised into class sub-folders under
`data/processed/rafdb_binary/`.

## Dataset statistics (original 7-class RAF-DB)

| Label | Emotion   | Train | Test |
|-------|-----------|-------|------|
| 1     | Surprise  | 1,290 | 329  |
| 2     | Fear      | 281   | 74   |
| 3     | Disgust   | 717   | 160  |
| 4     | Happiness | 4,772 | 1,185|
| 5     | Sadness   | 1,982 | 478  |
| 6     | Anger     | 705   | 162  |
| 7     | Neutral   | 2,524 | 680  |

After applying the 3-class mapping (surprise excluded):

| New Label | Class   | Train (approx) | Test (approx) |
|-----------|---------|----------------|---------------|
| 0         | happy   | 4,772          | 1,185         |
| 1         | upset   | 3,685          | 874           |
| 2         | neutral | 2,524          | 680           |

## License

RAF-DB is provided for **non-commercial research purposes only**.  By
downloading and using the dataset you agree to the terms on the official page.
