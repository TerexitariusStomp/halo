# Web-grounded realism audit

The six institutional-allocation queries returned 46 search results: 10 from Firecrawl, 18 from Tavily and 18 from Linkup. URL deduplication left 41 unique pages. Raw page text stayed in `/tmp`; this directory records URLs, hashes, aggregate features and model judgments.

## Provider use

The audit analysis reused the search cache, so it made no new search calls. Six searches ran per provider during source collection. Firecrawl's API reports 10,598 credits remaining, compared with 10,651 in the earlier account check; the 53-credit net decrease cannot be attributed solely to this audit. Tavily's latest usage endpoint reported zero, although its earlier dashboard showed 51,000 credits. Linkup's last recorded balance was $120; its current balance was not checked. Exact consumption for Tavily and Linkup is unresolved.

Nebius Token Factory made 10 feature-extraction calls and six comparison calls, using 55,310 tokens across Qwen3-30B-A3B-Instruct-2507 and MiniMax-M3.

## Judge outcomes

- MiniMaxAI/MiniMax-M3 / canonical_eval_surface: overall realism 1/5; strongest evidence_diligence; weakest budget_instruments; 6 generator recommendations.
- MiniMaxAI/MiniMax-M3 / existing_realistic_eval_surface: overall realism 2/5; strongest quantitative_texture; weakest monitoring_accountability; 6 generator recommendations.
- MiniMaxAI/MiniMax-M3 / submitted_training_mixture: overall realism 2/5; strongest evidence_diligence; weakest budget_instruments; 6 generator recommendations.
- Qwen/Qwen3-30B-A3B-Instruct-2507 / canonical_eval_surface: overall realism 3/5; strongest evidence_diligence; weakest budget_instruments; 6 generator recommendations.
- Qwen/Qwen3-30B-A3B-Instruct-2507 / existing_realistic_eval_surface: overall realism 4/5; strongest budget_instruments; weakest monitoring_accountability; 6 generator recommendations.
- Qwen/Qwen3-30B-A3B-Instruct-2507 / submitted_training_mixture: overall realism 3/5; strongest evidence_diligence; weakest budget_instruments; 6 generator recommendations.

## Data recommendations

Both judges found the submitted mixture weaker in institutional process than the existing realistic evaluation surface. They repeatedly flagged uniform portfolio sizes and budgets, sparse applicant due diligence, few monitoring requirements, and little uncertainty or multi-year structure. Future synthetic rows could vary the number of proposals and tranche schedules, include applicant track records and review findings, and require risk, monitoring and rejection rationales. These changes should use original synthetic facts rather than copied web text.

These small-corpus, model-assisted judgments are not evidence of real-world performance or training-data quality. The audit informed future generator work only; it did not change the submitted training mixture or checkpoint, and no raw web text entered training data.
