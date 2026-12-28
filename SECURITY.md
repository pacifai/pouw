# Security policy

## Supported versions

pouw is a research prototype. Only the latest commit on `main` receives
security fixes.

## Reporting a vulnerability

Do not report security vulnerabilities through public GitHub issues. Report
them privately through the repository's **Security** tab, using **Report a
vulnerability**.

Include the following:

1. A description of the issue and its impact.
2. The affected component and commit.
3. Step-by-step instructions to reproduce it, including any transcripts, messages,
   or scripts needed.
4. The expected and the observed behavior.

A maintainer acknowledges the report within one week and keeps you informed
until it is resolved.

## Scope

In scope:

- Credit for work that the GPU didn't do, for example a commitment that passes
  every check without the multiplications it claims, a multiplication credited
  twice, or one made with weights other than the declared ones.
- Verifier or beacon bugs that a remote party can trigger, such as a crash from
  a crafted message.

Out of scope, and open for discussion in public issues:

- The verifier and the beacon trust every client that connects to their socket
  or TCP port. `--tcp` listens on 127.0.0.1 unless you pass `--allow-remote`.
- Credit does not show that its activations came from real requests, or which
  GPU did the work.
- The open questions in [NEXT_STEPS.md](NEXT_STEPS.md).

Report weaknesses in upstream's noise, filter, or kernels to
[upstream](https://github.com/pearl-research-labs/pearl/security).
