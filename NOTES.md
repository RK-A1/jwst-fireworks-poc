# Field notes — building a VLM POC on Fireworks

A running log of friction, surprises, and "things I'd tell the product team," kept while building
this POC. (The Fireworks SA role explicitly values feeding customer signal back into the roadmap —
this is that signal, from the perspective of a developer hitting the platform cold over a weekend.)

Each note: what I expected → what happened → why it matters → what I'd suggest.

---

### 1. The serverless catalog ≠ the model-library page (highest-impact finding)
**Expected:** the model-library page filtered to "vision + serverless" lists the deployable set.
**Happened:** the page lists Qwen2.5-VL, Qwen3-VL, Llama-Vision, Phi-Vision, etc. as serverless — but
hitting the chat-completions endpoint with their IDs returns **HTTP 404 "Model not found,
inaccessible, and/or not deployed."** The only VLM IDs that actually return 200 on the shared
serverless endpoint are **`kimi-k2p5`** and **`kimi-k2p6`**. The account `GET /v1/models` endpoint
agrees (only those two report `supports_image_input: true` among 6 featured models). The docs' own
working examples only ever show `kimi-k2p5`.
**Why it matters:** an SA scoping a customer POC off the public listing would pick a model, write the
integration, and discover at first request that it needs a dedicated deployment — a scope/cost
surprise late in the cycle. The "what's serverless *right now*" set is the single most important
fact for a serverless-budget POC, and it's not discoverable from the catalog.
**Suggestion:** surface a real-time "serverless: available / dedicated-only" badge on the model card
that reflects endpoint reality, and/or a `GET /models?deployment=serverless` that returns exactly
the deployable-without-a-deployment set. A one-line note in the VLM guide ("only these VLM IDs are on
the shared serverless endpoint today") would save the discovery.

### 2. A "VLM" can be a reasoning model that eats your output budget
**Expected:** with `response_format` JSON-schema + `max_tokens: 200`, I'd get a short structured answer.
**Happened:** `kimi-k2p6` spent all 200 completion tokens "thinking" and returned **non-JSON / empty
content** — the structured answer never materialized. `kimi-k2p5` returned clean JSON at the same
settings. Same family, different behavior.
**Why it matters:** structured-output + a too-small `max_tokens` silently fails on reasoning-heavy
models; the caller gets an unparseable response, not an error. Easy to misread as "the model can't
classify."
**Suggestion:** when `response_format` is set, either reserve schema tokens after reasoning or warn
when generation is truncated before the structured payload closes. Docs could flag which serverless
models are reasoning-heavy. (My code compensates with a higher `max_tokens` + a defensive JSON
extractor that tolerates think-prefixes.)

### 3. Zero-shot frontier VLM ≠ a purpose-trained small model (the core result)
**Expected (the POC's original hypothesis):** a hosted frontier VLM beats my 82.4% ResNet out of the box.
**Happened:** zero-shot `kimi-k2p5` scored **47.5%** on the 200-image test set — *below* the ResNet
baseline — at **95% stated confidence** (calibration error 48%). Mean confidence is **95% whether the
answer is right or wrong**: the confidence score carries no signal.
**Where it fails (diagnostic):** strong on photogenic classes (nebula 100%, solar system 86%) but
collapses on the domain-convention classes — **observatory/engineering 22%** (telescope hardware &
people read as "galaxy/nebula/deep field") and **star 6%** (diffraction-spike images get dumped into
"unclassified"). It has general vision; it lacks *this domain's labeling conventions*.
**Why it matters:** this is the real consulting insight an SA delivers — for a domain classification
task, don't reach for a bigger zero-shot model and prompt-engineering; the gap is domain grounding,
which is exactly what SFT addresses. It reframes the POC from "does the VLM win?" to "what does it
take to make it win, and is that worth it vs the incumbent?" Far more useful to a customer.
**Implication for the demo:** the fine-tune tier is the heart of the story, not a bonus. And the
95%-flat confidence is the textbook case for trace-level eval/observability (Langfuse) — you cannot
catch this failure mode from the model's own confidence.

### 4. Structured output + a reasoning model needs a *big* token budget (or it silently fails)
**Expected:** `max_tokens: 1024` is plenty for a `{label, confidence, reasoning}` payload (~60 tokens).
**Happened:** `kimi-k2p6` is reasoning-heavy — at 1024 tokens it spent the whole budget on an internal
chain-of-thought ("The user wants me to classify a JWST image. Let me look...") and got **truncated
before emitting any JSON**, so ~22% of calls returned unparseable output and failed (after 3 retries
each → wasted tokens + ~5× slower). Raising to **8192** fixed it: clean JSON every time, actual
reasoning length 300–1700 tokens.
**Why it matters:** with `response_format` set, a reasoning model that runs out of budget produces a
*200-status, well-formed response with no structured payload* — not an error. A customer instrumenting
this would see mysterious parse failures, not an obvious "raise max_tokens" signal. The right
`max_tokens` for structured output on a reasoning model is qualitatively different from a
non-reasoning one.
**Suggestion:** when `response_format` is set and generation is truncated by `max_tokens` before the
schema closes, return a `finish_reason: "length"` the caller can't miss (it does come back, but is
easy to overlook) — or better, a distinct warning/usage flag. A docs note ("reasoning models need
much larger max_tokens for structured output") would prevent the discovery. My fix: per-model
`max_tokens` in the registry (k2p6 → 8192) + a defensive parser that strips think-prefixes.

### 5. VLM fine-tuning cost is image-token-dominated — and ~40× a naive estimate
**Expected:** with images downscaled to 1024px (~1.1k tokens each at inference), a 466-example SFT
dataset would be ~0.5M tokens → ~$0.27/epoch.
**Happened:** Fireworks' `dataset get` reports **23.1M estimated tokens for 466 examples =
~49,600 tokens/example** — the training pipeline tokenizes each image at full tile resolution,
~45× the inference image-token count. Billing is `dataset_tokens × epochs × $0.50/1M`, so:
**1 epoch ≈ $11.57, 2 epochs ≈ $23** — the latter *over* a $20 budget, from a 466-image dataset that
sounds tiny.
**Why it matters:** this is the single biggest "scope a POC correctly" trap for VLM fine-tuning. A
customer estimating cost from inference image-tokens (or from text-FT intuition) would be off by
1-2 orders of magnitude and either over-commit budget or get a billing surprise. The lever isn't the
per-token rate — it's example count × epochs × image resolution.
**Suggestion:** show the estimated billable token count (and a $ estimate) in the fine-tuning UI/CLI
*before* the job starts, and document the image-token multiplier prominently in the VLM-FT guide with
a worked example. `firectl dataset get` does expose the token count after upload — surfacing it at
`sftj create` time as "this run will train ~X tokens ≈ $Y" would close the gap entirely.
**Status:** dataset built + uploaded + validated on Fireworks (READY, 466 ex, CHAT format); cost
modeled at ~$11.57/epoch. Scoped as the POC's documented **next step** rather than run this weekend —
the bake-off is a complete story on its own, and the fine-tune is one `firectl sftj create` away
whenever the budget call is made. (This is the "manage scope, ship the compelling core, stack-rank the
rest" discipline the POC is meant to demonstrate.)

### 6. firectl onboarding: Homebrew tap-trust + an api-key/OAuth split
**Expected:** `brew install firectl`, set the API key, go.
**Happened:** two small snags. (a) `brew install fw-ai/firectl/firectl` fails with "Refusing to load
formula from untrusted tap" — newer Homebrew requires `brew trust fw-ai/firectl` first; the error
exits *after* the tap step so an automated install looks like it succeeded when it didn't. (b)
`firectl set-api-key` does persist the key to `~/.fireworks/auth.ini` and dataset/sftj/deployment
commands work with it, but `firectl whoami` still errors ("not signed in, run firectl signin") because
that one path wants the OAuth id_token. Mildly confusing signal that auth is broken when it isn't.
**Why it matters:** first-five-minutes friction is exactly the "integration friction and iteration
speed" the role is about — these are 2-minute fixes once you know them, but a cold developer burns
time. **Suggestion:** the install docs could call out the `brew trust` step explicitly, and `whoami`
could fall back to the API key (or say "authenticated via API key" instead of "not signed in").

<!-- more notes appended as the build proceeds -->
