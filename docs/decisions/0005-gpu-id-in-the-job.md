# 0005: Self-reported GPU IDs

**Status:** withdrawn in v0.2.0

The plugin sent its GPU's ID, and the verifier gave each ID its own keys.
Nothing signed the ID, so a dishonest host could name any GPU. Naming the GPU
takes hardware attestation, which is not supported yet. Even a signed ID would
show only that the GPU exists, not that it did the work, since another GPU can
work under its keys ([NEXT_STEPS](../../NEXT_STEPS.md)). The full record is in
[v0.1.0](https://github.com/pacifai/pouw/blob/v0.1.0/docs/decisions/0005-gpu-id-in-the-job.md).
