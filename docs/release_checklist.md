# Submission release checklist

- Preserve existing Git commits and executed notebooks; never replace `.git` or fabricate history.
- Review data and pretrained model distribution terms and institutional policy before distributing the model ZIP or public benchmark examples. Keep repository private if required and grant the instructor access.
- Upload the generated `contractlens_frozen_models.zip` as a Release asset with tag `v2.0.0`, not a tracked Git file.
- Verify the release asset is downloadable by the instructor and matches the manifest.
- Clone the published repo into a NEW folder. Follow README from scratch; run the CPU smoke test.
- Verify all original research notebooks are present and that their actual outputs are retained.
- Document any package mismatch or failed smoke test. No retraining on test results.
- Submit the repo link, data citations, and author-written report.
