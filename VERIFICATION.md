# Snapshot verification

- All 4 model files match the pinned Hugging Face revision; safetensors contains 812 tensor entries.
- All 586 LIBERO files match the pinned Hugging Face revision.
- The tokenizer matches the historical SHA256 and live original Google Storage download.
- The download client passed 8 offline tests.
- A fresh GitHub clone restored and verified all 591 original files using the prepared release cache.
- A GitHub download roundtrip restored and verified the tokenizer and 586 LIBERO files.
- All 11 Release artifacts match GitHub server SHA256 digests, including seven model parts. A full model redownload roundtrip was not performed.

See VERIFICATION.json for asset IDs and digests. No GPU, simulation, PPO or Qwarm execution was required.
