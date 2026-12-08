# Sample lots

Each folder is one lot in the `vrce-lot` format: a `lot.json` and the photos it
lists. In the UI, **New assessment → Import lot folder…** and pick the folder
(or drop `lot.json` together with the photos on the photo area). The form and
the photo list are filled; check them and press **Run assessment**.

To make a new sample, add the photos and fill in the form, then press
**Export lot folder…**. In Chrome and Edge you pick a folder, and a new
subfolder named after the car (`2014-chevrolet-sonic-lt-sedan`) gets
`lot.json` and the photos. An existing folder is never overwritten; the name
gets `-2`, `-3` and so on. Other browsers download the same folder as a `.zip`.
The export holds the `lot` and the `photos`; add `expected`, `source` and
`notes` by hand.

`tests/test_samples.py` checks every sample against the API's own validation, so
a sample that the API would reject fails CI.

## Format

```json
{
  "format": "vrce-lot",
  "version": 1,
  "lot": { "year": 2016, "make": "Subaru", "model": "Levorg", "primary_damage": "front_end" },
  "photos": [
    { "file": "01-front-left.jpg", "view": "front left", "caption": "Bumper split at the left corner" }
  ],
  "expected": { "damaged_parts": [ { "part": "front bumper", "severity": "moderate" } ] },
  "source": { "license": "CC0 1.0", "author": "…", "files": { "01-front-left.jpg": "…" } },
  "notes": "Free text for people; the importer ignores it."
}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `format`, `version` | yes | Always `"vrce-lot"` and `1`. The importer refuses anything else. |
| `lot` | yes | The `LotInput` fields exactly as the API takes them (`src/domain/lot.py`). Choice fields use the enum values (`front_end`, `salvage`, `km`, …). Unknown keys are reported and ignored by the UI; the API would reject them. |
| `photos` | yes | Photo files in display order, relative to the folder. Only `file` is read by the importer; `view` and `caption` are notes for people. If the list is missing, the UI takes every image in the folder in name order. |
| `expected` | no | What a person sees on the photos, for evaluating the damage stage later. Not sent to the API. |
| `source` | no | Where the photos come from and their licence. Required for anything in this repository that we did not shoot ourselves. |
| `notes` | no | Anything else. |

Limits are the API's: at most 30 photos, JPEG / PNG / WebP, 10 MB and 50 megapixels
each.
