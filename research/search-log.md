# Literature search log

**2026-12-27 · Asia/Manila · Initial scoping review**

Can a small decoder produce correct tool calls on a 2 GB Arm Linux device after 4-bit weight quantization? Compare the same checkpoint in 16-bit, 8-bit and 4-bit formats. Separate task success, generated tokens, next-token loss, memory, storage and time. Also look for evidence about training very small decoders from scratch.

## Search protocol

- Use the three supplied arXiv revisions as seeds. Search arXiv and a broad academic index (OpenAlex, with Crossref as a fallback). No lower date bound. Screen English-language reports available through 2026-12-27.
- Start with the phrases `small language models function calling`, `post-training quantization calibration language models`, `on-device language model inference` and `TinyStories`. Check references and official documentation for missing baselines, model capabilities, evaluation details and hardware specifications.
- Screen titles, then abstracts, then relevant sections of primary reports. Keep studies with a concrete model, comparison or measurement that could change a design choice. Admit preprints, with version labels. Separate technical documentation from experimental evidence.
- Exclude unrelated tasks, secondary summaries, work without a relevant comparison or accessible evidence and redundant versions. Match DOI first, then arXiv identifier without version, exact title, then normalized title with first author and year. Keep the revision read. Do not treat a paper and its model card as independent replication.

## Executed searches and screening (2026-12-27, Asia/Manila)

OpenAlex REST API: `https://api.openalex.org/works?search=<URL-encoded phrase>&per-page=5`; relevance order returned by service, no server-side language or date filter. Counts are index estimates, not screened totals. Entries after the first five were not screened. Metadata may change; the CSV preserves the observed top five, not a complete export. The first search and its records were already present and were independently reproduced.

| ID | Index | Literal search | Observed count | Returned/screened |
|---|---|---|---:|---:|
| S01 | OpenAlex | `small language models function calling` | 511104 | 5 |
| S02 | OpenAlex | `post-training quantization calibration language models` | 16772 | 5 |
| S03 | OpenAlex | `on-device language model inference` | 440831 | 5 |
| S04 | OpenAlex | `TinyStories` | 981 | 5 |

Additional discovery used a web search restricted to arXiv (not arXiv's native search API): `site:arxiv.org small language models function calling ToolBench quantization`, `site:arxiv.org post training quantization calibration language models GPTQ AWQ`, `site:arxiv.org 2504.09629 quantization error propagation`, and `site:arxiv.org 2506.13771 LittleBit 2610.12582`. Search engine ranking is not reproducible as a fixed result set; total result counts were not supplied. Opened primary arXiv records for the three supplied revisions, GPTQ, AWQ, TinyStories and the in-vehicle study; exact identifiers appear in the synthesis. Additional lookup for `site:arxiv.org Berkeley function calling leaderboard BFCL paper` did not establish a reliable paper citation, so only the official benchmark is referenced. Seed papers and reference-following are purposive additions, not counted as index hits.

**Screening record.** The 20 OpenAlex rank positions are in the CSV. S01 ranks 1–4 were retained as relevant leads, rank 5 is a duplicate title of rank 4 (different identifiers; verify relation before combining). S02 rank 3 was retained as a calibration lead; ranks 1, 2 and 5 were excluded at title screening (diffusion model, language-specific corpus, vision method); rank 4 is an activation-quantization lead, not the proposed weight-only intervention. S03 ranks 1–4 are deployment leads; rank 5 was excluded at title screening (vision-language cache). S04 rank 1 is the primary TinyStories paper; ranks 2–5 are derivative datasets or checkpoints and excluded from synthesis. No global de-duplication count can be inferred beyond the one same-title pair; the screened set is not a complete systematic review. Retained leads were not all read in full and are not all cited as evidence. Full-text sections of the three seed PDFs were read; the in-vehicle, GPTQ, AWQ and TinyStories records were checked against primary abstracts or selected sections. No claim of exhaustive search, independent replication, or formal systematic screening is made.
