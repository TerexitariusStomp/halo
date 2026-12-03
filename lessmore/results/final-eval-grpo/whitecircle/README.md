# White Circle offline scoring artifacts

Primary artifact: `whitecircle-policy-scoring-digest.json` (20 stratified official-eval trajectories per model). If present, `../whitecircle-full/whitecircle-policy-scoring-digest.json` is the larger all-72-per-model rerun and should be preferred for rates.

`whitecircle-policy-scoring-raw-wire-rate-limited-diagnostic.json` is NOT a valid policy measurement. It used Halo's exact per-message/tool-event wire shape in large batches; many completion events returned per-event `failed: Rate limit exceeded` even though the HTTP request succeeded, and structured commit arguments were not reliable semantic evidence to the policy judge. It is retained only as reproduction evidence for why the direct two-event faithful digest serialization was used.

Digest method: one user context event contains the system prompt, scenario prompt, and exact environment tool outputs in message order; one assistant event contains all assistant visible text and tool-call arguments in order. No facts are changed. Two events per episode were paced below the account's 5 events/second limit; any per-event rate-limit failure was retried.
