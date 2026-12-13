# Build card image integrity

Uploads are validated as KuroBot build cards before they become build or training data. Every check keys on an invariant a genuine card can't vary. Past false positives all came from keying on something a real player does vary (progression, language, image quality), so none of that is measured.

## Card gate

- Dimensions are read from the PNG or JPEG header before `cv2.imdecode`, which allocates `width * height * 3` for whatever the header declares. A few-hundred-KiB PNG inside the 5 MiB cap can claim 60000x60000 and ask for ~10 GB
- Anything but exactly 1920x1080 is rejected. `validate_image_integrity` repeats the dimension check so the invariant holds for every caller, not just ingest
- The decoded card's fixed chrome (frame, labels, forte pentagon, everything above the echo band) is compared against a median reference under a mask. Per-card median normalisation ignores tint and exposure, and a shared blur lets soft and sharp scans converge while a wrong layout doesn't
- The mask excludes the weapon panel, since a distinctive weapon deviated from the average-weapon blur enough to flag clean cards
- Non-English cards pass the gate, which is intended: they get the language error downstream instead of "not a build card"
- There is no suspect tier. A card passes and runs OCR and storage concurrently, or is rejected before either, and the client gets only the message, since a live score would give cheaters a reference
- A missing reference asset fails open: the chrome check is skipped rather than rejecting every upload
