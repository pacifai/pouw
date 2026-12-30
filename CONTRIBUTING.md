# Contributing

This guide covers the layout, the commands, the build and tests, and the rules
for changes. The [README](README.md) describes the protocol.

## Layout

The code follows the protocol's algorithms, and uses its words.

| Protocol | Path |
|---|---|
| 2 SETUP | `src/pouw/setup/`: `declared_weights.py`, the declared model's matrices as the GPU holds them; `settings.py`, the config file; `checkpoint_download.py` |
| 3 ISSUE_KEYS | `src/pouw/beacon/`: `issuer.py`, fresh keys; `signatures.py`, the beacon's signatures; `service.py`, its calls |
| 4 NOISY_MULTIPLY, 5 COMMIT, 6 OPEN | `src/pouw/prover.py`, both kinds of prover's commitments and openings, and an honest prover on the CPU. A GPU multiplies in upstream's plugin with `patches/`; `gpu_feed.py` copies what it leaves into shared memory, and `committer.py`, a process of its own, commits to it in time |
| 5 COMMIT, for both sides | `src/pouw/commitment.py`: claims, the commitment's digest, its picks, and the share of work they could miss; `tile_hashes.py`, the tree over the tiles' hashes |
| 7 CHECK | `src/pouw/verifier/`: `check.py`, one method for each line; `key_source.py`, whether the verifier is online or reads signatures; `service.py`, its calls and log; `credit.py`, a log added up |
| Transcripts | `src/pouw/transcript.py`, the file; `verifier/service.py` reads it |

| Path | Contents |
|---|---|
| `src/pouw/upstream/` | The only code that imports upstream's library, and that uses its names |
| `src/pouw/cli.py`, `json_rpc.py` | The commands, and the client and server of every call |
| `src/pouw/coverage.py` | The share of a GPU run's work that ran noisy |
| `tests/` | [docs/testing.md](docs/testing.md) says what each file proves |
| `scripts/` | Upstream's checkout, a GPU host's setup, a run there, and a short test of the patches on a GPU |
| `patches/` | Changes to upstream's code, each with its evidence |
| `docs/decisions/` | Decision records |

A commitment's path through the code: `Prover.multiply`, `Prover.commit` and
`Prover.openings` in `prover.py`; then `Verifier.commit` and `Verifier.open`
in `verifier/check.py`.

## Commands

| Command | Action |
|---|---|
| `verify` | Issue keys, and check commitments and openings as they arrive |
| `prove` | Run the CPU prover on random activations |
| `commit` | Commit to what a GPU computes. The server starts it |
| `beacon` | Issue signed keys and timestamp commitments, with no verifier |
| `check-transcripts` | Check transcripts, long after the prover wrote them |
| `credit` | Add up the work that a verifier's log credits |
| `coverage` | Break a GPU run's work down by operation and what ran noisy |
| `fetch-tensors` | Download single tensors from a Hugging Face checkpoint |
| `settings` | Print values of the config file, for the scripts |

`python -m pouw <command> --help` lists each command's options.
[`pouw.toml`](pouw.toml) holds every setting at its default and says what it
does. Pass an edited copy with `--settings`, the same one to both sides.

The calls between a prover and a verifier are `commit` and `open`, and a
beacon adds `timestamp`. Upstream's plugin asks either for keys with
`getMiningInfo`.

## Build and test

```bash
docker build -t pouw-local -f docker/Dockerfile .
docker run --rm -v "$PWD":/work pouw-local python -m pytest -q
```

`tests/test_real_weights.py` needs four tensors of the real checkpoint and
skips itself without them. The README's command fetches them, and CI runs it.

To write a transcript with only a beacon running, and check it afterward,
inside the image:

```bash
echo "proven_share = 0.5" > local.toml   # few picks, to keep it short
WEIGHTS="--weights data/llama-sample.safetensors --settings local.toml"
python -m pouw beacon --key runs/beacon.key --settings local.toml &   # prints its public key
python -m pouw prove $WEIGHTS --matrix model.layers.0.self_attn.o_proj.weight --m 4 --commitments 1 \
  --transcript runs/transcript.jsonl
python -m pouw check-transcripts runs/transcript.jsonl $WEIGHTS --beacon-key <public key> --log runs/log.jsonl
python -m pouw credit runs/log.jsonl
```

### GPU

Upstream's kernels need a Hopper GPU, such as an H100, and a driver that
supports CUDA 13. Upstream's plugin also runs on a B200 or a B300, where the
patches write no hashes. Copy the repository to the host and run:

```bash
bash scripts/setup_pod.sh     # builds upstream with the patches, and downloads the model
bash scripts/serve.sh         # a beacon, vLLM with noise, a committer, a benchmark, and the coverage
```

The first run on a host compiles kernels, so its time is not comparable with
later runs. The committer hasn't run beside a GPU yet
([NEXT_STEPS.md](NEXT_STEPS.md)). It holds what the GPU computes in host
memory until the picks are opened, 14 GB for each second of full load by
arithmetic, and leaves out what finds no room.

## Rules

- Change upstream's code only through `patches/`. Each change is a `git diff`
  against the pinned commit, saved with a numbered name and described in
  `patches/README.md` with what proves that it works. Keep patches small, and
  leave upstream's tile format and hashing unchanged.
- Move the upstream pin deliberately. `patches/UPSTREAM` holds the commit
  that `docker/Dockerfile` and `scripts/setup_pod.sh` build. To move it,
  change that file, check that every patch applies, and rerun the tests.
- Use the protocol's words, in code, commits and documents: prover, verifier,
  beacon, activations key, weights key, tile, claim, commitment, picks,
  opening, proven share, credit, declared weights, filter. Upstream's own words
  stay in `src/pouw/upstream/` and `patches/`.
- Credit Pearl Research Labs in the README only. Elsewhere, call their code
  *upstream*, or name the part, such as the plugin.
- Give each check a test in which a prover breaks it, and update
  [docs/testing.md](docs/testing.md).
- Keep data out of git: checkpoint tensors in `data/`, and run logs in `runs/`.
- Compare times only within one session. Pods differ in speed.
- Report results as measured, including cheats that pass and mixed results.
- When an item in `NEXT_STEPS.md` ships, delete it there and record the result
  in the README or a decision record.
