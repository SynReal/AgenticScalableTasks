# Different seeds in a natural-language batch

With the original planner, asking for two countertop-to-sink tasks with different
seeds, layout 1 and style 1 could yield a clarification and no drafts. The prompt
listed "seed" as unsupported without distinguishing automatic per-task sampling
from a prescribed numeric seed. A completed conversation job was not evidence
that either task had been generated.

The planner now describes how one plan produces multiple instances. The
constructor uses a per-request starting seed and a permutation of the 32-bit
seed space, so attempts in a batch stay distinct even on a fixed layout and
style. Exact user-selected or shared seeds remain outside this interface.

The server regression submitted the original Chinese request to the live chat
model, obtained two native packages with distinct seeds and read both previews.
Deleting the conversation retained the saved package and removed the other
draft. Two independent simulator environments restored the same saved state.
This last check also surfaced a stray literal newline escape in the native
probe test; CI now checks Python syntax even without simulation assets.

To repeat the check with your own assets and provider, run
`AST_LIVE_GENERATE=1 "$PY" tests/native_http_smoke.py`. Set
`AST_LIVE_EXECUTE=1` as well to require a real rollout, native replay and video.
