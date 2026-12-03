import hashlib
import requests
import json
import os
import logging
import threading

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# content hash -> explanation.
#
# Keyed on the chunk text, NOT on concept_id. That distinction is the whole
# point: concept ids are positional within a single query's clustering
# ("concept_0", "concept_1", "unclustered") and restart from zero on every
# query. Keying on the id alone meant the second query's `concept_0` — a
# completely different cluster, about a completely different part of the
# codebase — hit the first query's cached entry and returned its explanation.
# The failure is silent and confidently wrong: the panel shows a fluent,
# plausible write-up of something the node has nothing to do with, and the
# only tell is that it doesn't match the label.
#
# Hashing the content instead makes the key mean what the original comment
# claimed it meant ("explanations don't change unless the underlying chunks
# do"), and keeps the property that actually mattered — re-clicking the same
# node is instant — while adding a genuinely useful one: the same cluster
# recurring across two different queries reuses the work correctly.
summary_cache = {}

# Persisted alongside the vectorstore so it survives a restart.
#
# This is not an optimization, it's what makes the click path dependable. The
# free-tier models measure 7-23s on a realistic prompt, vary run to run, rate-
# limit (429) after one or two requests, and get delisted without notice -- two
# of the three IDs configured here 404'd between sessions. Nothing about model
# ordering fixes that.
#
# But an explanation is a pure function of the chunk text it was built from, so
# it only ever needs computing once. Generating them ahead of time and reading
# them back from disk turns the slowest, least reliable step in the app into a
# local dictionary lookup that cannot fail or rate-limit. In-memory only, the
# work was thrown away on every `--reload`.
_CACHE_PATH = os.path.join("vectorstore", "explanations.json")
_cache_lock = threading.Lock()


class ExplanationUnavailableError(Exception):
    """No explanation could be produced: no API key, or every model failed.

    A typed exception so the router can answer 503 ("try again later") instead
    of letting a raw ValueError become a 500 with a stack trace. The distinction
    is real: the app is working, one optional upstream dependency is not.
    """


# Shortest response accepted as a real explanation.
#
# A 200 from these free-tier endpoints does not mean an answer came back. They
# return fragments -- a stray sentence, a truncated preamble -- when a reasoning
# model spends its token budget before writing anything. The existing on-disk
# cache still contains one such entry at 42 characters, which was written once
# and, because the cache is permanent, would have been served for that concept
# forever.
#
# 120 characters is roughly two sentences: below anything that could describe
# what a piece of code does, above anything a real explanation would ever be.
# Deliberately a floor on obvious non-answers, not a quality judgement.
MIN_EXPLANATION_CHARS = 120


def _is_usable(explanation) -> bool:
    return isinstance(explanation, str) and len(explanation.strip()) >= MIN_EXPLANATION_CHARS


def _load_cache() -> None:
    """Populate the in-memory cache from disk. Best-effort by design: a corrupt
    or absent file must degrade to 'generate on demand', never to a failed
    import.

    Everything on disk is loaded, including entries below the quality floor.
    Those are rejected at *lookup* time instead (see summarize_concept), which
    gets the behaviour right in both directions: a historical bad entry behaves
    as a cache miss and is regenerated, and nothing is silently dropped from the
    file the next time the cache is persisted.
    """
    try:
        with open(_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            summary_cache.update(data)
            unusable = sum(1 for v in data.values() if not _is_usable(v))
            logger.info(
                "Loaded %d cached explanation(s) from %s%s",
                len(data), _CACHE_PATH,
                f"; {unusable} below the {MIN_EXPLANATION_CHARS}-char floor "
                "and will be regenerated on first use" if unusable else "",
            )
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning("Could not read explanation cache (%s); starting empty", e)


def _persist_cache() -> None:
    """Write the cache out. Atomic via temp-file rename so an interrupted write
    can't leave a truncated file that then fails to parse on next boot."""
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        tmp = _CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(summary_cache, f)
        os.replace(tmp, _CACHE_PATH)
    except Exception as e:
        logger.warning("Could not persist explanation cache: %s", e)


def _cache_key(chunks) -> str:
    """Stable fingerprint of the chunk text an explanation was built from."""
    joined = "\x1f".join(c["chunk_meta"]["content"] for c in chunks[:10])
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


_load_cache()


def summarize_concept(chunks, label=None, concept_id=None, force=False):
    if not chunks:
        return "No content available for this concept."

    cache_key = _cache_key(chunks)
    if not force:
        cached = summary_cache.get(cache_key)
        # `_is_usable`, not `in`: a historical entry below the floor is a miss,
        # so it gets regenerated once and replaced rather than served forever.
        if _is_usable(cached):
            return cached

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    if not OPENROUTER_API_KEY:
        # Typed, not ValueError. The frontend prefetches explanations for every
        # node as soon as a graph renders, so with no key configured this fired
        # once per concept and FastAPI answered each with a 500 and a stack
        # trace. The app is fine; one optional dependency is unconfigured, and
        # that is a 503 the UI can state plainly.
        raise ExplanationUnavailableError(
            "OPENROUTER_API_KEY is not set; explanations are disabled."
        )

    joined = "\n\n".join(c["chunk_meta"]["content"] for c in chunks[:10])  # truncate to top 10 for safety

    prompt = (
    "You are a senior software engineer and technical writer.\n"
    "Your task is to read the following code and documentation chunks, "
    "then produce a clear and concise explanation of:\n"
    "1. What the code does (step-by-step if needed).\n"
    "2. The core concept, pattern, or functionality it represents.\n"
    "3. Any important interactions between components or functions.\n\n"
    "Guidelines:\n"
    "- Base your explanation ONLY on the provided chunks.\n"
    "- If multiple chunks are related, explain how they fit together.\n"
    "- Focus on clarity and correctness; avoid unnecessary speculation.\n"
    "- Keep the explanation concise but informative.\n\n"
    "Here are the provided chunks:\n\n"
    f"{joined}\n\n"
    "Now, provide your explanation:"
)


    # Ordered by measured latency *on a realistic prompt*, which is not the
    # same thing as latency on a toy one and is the only measurement that
    # matters here. Timed against ~1,500 input tokens (10 retrieved chunks —
    # i.e. an ordinary node click):
    #
    #   inclusionai/ling-3.0-flash:free               4.0–5.0s   <- primary
    #   nvidia/nemotron-3-nano-30b-a3b:free           7.5–12.7s
    #   nvidia/…-omni-30b-a3b-reasoning:free          40.5s
    #
    # The reasoning model used to be first: on a short test prompt it answers
    # in ~2s, which is how it earned that slot. On a real one it needs 40s, so
    # it burned the entire timeout on *every* cold node click before falling
    # through — a measured 14.8s of dead air on the one interaction the whole
    # demo is built around. It stays as a last resort, not a first choice.
    #
    # These are all $0/token free-tier endpoints, so latency varies with load;
    # the null-content guard below matters more than the exact ordering.
    # Verified against OpenRouter's live catalog. Two of the three IDs that
    # were here previously now 404 -- they were delisted between one session
    # and the next, which is the third time this project has been bitten by
    # free-tier model churn. Assume these will rot too; `scripts/` has no
    # checker, so the tell at runtime is a fast 404 followed by a fallthrough.
    #
    # Measured on a realistic ~1,500-token prompt, sequentially:
    #   poolside/laguna-s-2.1:free   17.7s   2.2k chars
    #   minimax/minimax-m2.7:free    17.8s / 23.0s   2.7-2.9k chars
    #   liquid/lfm-2.5-2.6b:free      7.4s   3.2k chars (but returned NULL on
    #                                        a second run -- budget spent on
    #                                        hidden reasoning)
    #
    # None of these is fast enough to sit behind a click, and all of them
    # rate-limit (HTTP 429) after one or two requests. That is why the cache
    # below is persisted to disk rather than treated as a nice-to-have: the
    # demo path depends on explanations being pre-generated, not on any of
    # these responding in time. See `warm_explanations`.
    models_to_try = [
        "liquid/lfm-2.5-2.6b:free",
        "poolside/laguna-s-2.1:free",
        "minimax/minimax-m2.7:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    ]

    # Doing two jobs. Latency: uncapped, these models happily emit 16k+
    # characters and take proportionally longer to do it. Readability: the
    # result renders in a 384px side panel, where a wall of text is worse than
    # a paragraph even when it costs nothing.
    #
    # Not lower than this, though — reasoning models bill hidden reasoning
    # tokens against the same budget, so a tight cap gets spent thinking with
    # nothing left over to answer with. Verified: ling-3.0-flash at
    # max_tokens=500 returns HTTP 200 with `content: null`; at 1200 it returns
    # 2.5–3.6k characters of real explanation.
    MAX_TOKENS = 1200

    explanation = None

    for model_name in models_to_try:
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json"
                },
                data=json.dumps({
                    "model": model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "max_tokens": MAX_TOKENS
                }),
                # Guards the demo path: worst case is this number times the
                # number of models tried. The primary model answers in 4-5s on
                # a real prompt, so 12s is ~2.5x headroom for free-tier load
                # variance without letting a single stalled model eat the room.
                timeout=12
            )

            if response.status_code == 200:
                res_data = response.json()
                if res_data.get("choices"):
                    content = res_data["choices"][0]["message"].get("content")
                    # A 200 with null/empty content happens when a reasoning
                    # model exhausts its budget before emitting a final
                    # answer. Treat it as a failure and try the next model
                    # rather than "succeeding" with nothing to show. The same
                    # goes for a too-short fragment: same cause, same non-answer,
                    # and it would otherwise be cached permanently.
                    if _is_usable(content):
                        explanation = content
                        # Which model actually answered was previously
                        # unknowable: only failures were logged, so a
                        # successful fallthrough left no record of what
                        # produced the text. Model name only, never the key or
                        # the response body.
                        logger.info(
                            "Explanation generated by %s (%d chars)",
                            model_name, len(content),
                        )
                        break
                    logger.warning(
                        "OpenRouter model %s returned %s, trying next.",
                        model_name,
                        "empty content" if not content
                        else f"only {len(content.strip())} chars "
                             f"(floor is {MIN_EXPLANATION_CHARS})",
                    )
            else:
                # Model name and status code only.
                #
                # This used to append `response.text[:150]`. Today OpenRouter's
                # error bodies are harmless JSON, but a logging contract should
                # not depend on an upstream service continuing to be
                # well-behaved: the body is arbitrary text from a third party,
                # it can change shape without notice, and on some providers it
                # echoes parts of the request back. The status code is what
                # actually tells you what happened -- 401 configuration, 429
                # rate limit, 404 delisted, 5xx upstream -- and it cannot carry
                # anything it should not.
                logger.warning(
                    "OpenRouter model %s failed with HTTP %s",
                    model_name, response.status_code,
                )
        except Exception as e:
            # Exception *type*, not its message. The type is the diagnosis here
            # (ReadTimeout vs ConnectTimeout vs ConnectionError vs
            # JSONDecodeError are different problems), while the message is the
            # one field that could carry a fragment of the response body -- a
            # JSON parse error over a malformed reply being the obvious way in.
            logger.error("Request to %s failed: %s", model_name, type(e).__name__)

    if explanation is None:
        # Every configured model failed, timed out, rate-limited or returned a
        # non-answer. Nothing is cached: a transient outage must not become a
        # permanent bad entry for this concept, and the cache is on disk, so
        # permanent would mean permanent rather than "until the next restart".
        raise ExplanationUnavailableError(
            f"all {len(models_to_try)} configured models failed to return an explanation"
        )

    with _cache_lock:
        summary_cache[cache_key] = explanation
        _persist_cache()
    return explanation
