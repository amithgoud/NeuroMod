# AAT report

The report generator writes a profile-specific report with editable cover fields, the two AAT phases, artifact links and SDG justification. Generate it after analyzing the experiment.

```text
python -m neuromod.cli report --profile full
```

Open `artifacts/full/report.md` beside its tables and figures. Fill in student details and faculty fields, confirm dataset acceptance and add page numbers if exporting. Keep the profile designation when presenting pilot or smoke outputs.

The completed reduced design uses `artifacts/reduced/report.md`. Generate it again with `python -m neuromod.cli report --profile full --output-dir artifacts/reduced`. Use the reduced designation on slides and in the report cover materials.
