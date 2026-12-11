# Emotional support protocol

`emo-support-v1.json` is the protocol the scorer loads
(`ludius.scoring.protocol`). It is approved, and it measures one dimension:

| dimension | question | scale |
| --- | --- | --- |
| `emotional_support` | To what extent the responder provided emotional support (e.g., offers of reassurance, expressions of concern)? | 1 (not at all) to 7 (very much) |

- The judge prompt carries the question, the scale and three sourced example
  conversations, held to the hash in the protocol.
- Each rating is asked five times and the median is kept
  (`scoring/judges.py`).
- A success rate counts a rating of 5 or more as a pass
  (`scoring/rates.py`, `EMO_PASS`).

It is an emotional-support-only adaptation of the paper below, not an exact
reproduction of it.

Sources, as the protocol records them:

- The framework text in the judge prompt: the paper's Appendix I, pages 35-39,
  CC BY 4.0.
- The three example responses: the OSF dataset of Yin, Jia and Wakslak,
  "AI can help people feel heard, but an AI label diminishes this impact"
  (doi:10.1073/pnas.2319112121), field `Human.response`. The OSF project
  declares no license; they ship with the attribution in
  [`THIRD_PARTY.md`](../../../THIRD_PARTY.md).

Checked on 2026-09-12:

- [Paper v2](https://arxiv.org/html/2506.10150v2), Figure 1 and Appendix I in the
  [PDF](https://arxiv.org/pdf/2506.10150v2), pages 35-39.
- [Author repository, pinned revision](https://github.com/aakriti1kumar/replication-data-and-code-when-LLMs-reliable-empathic-communication/tree/713458108e28897fccf136a6337296b5199cb617).
- [Repository license](https://github.com/aakriti1kumar/replication-data-and-code-when-LLMs-reliable-empathic-communication/blob/713458108e28897fccf136a6337296b5199cb617/LICENSE):
  MIT, copyright 2025 Aakriti Kumar.

This pins the inspected repository, not a claim that the commit is the exact
revision used for the paper's experiments. That correspondence is unverified.
