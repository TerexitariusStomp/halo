-- x402 payments, identity, and free-tier controls
CREATE TABLE IF NOT EXISTS identities (
  id TEXT PRIMARY KEY,               -- provider:provider_user_id
  provider TEXT NOT NULL,            -- 'github' | 'wallet'
  provider_user_id TEXT NOT NULL,
  login TEXT,
  account_created_at TEXT,           -- upstream account creation (anti-sybil)
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE(provider, provider_user_id)
);
CREATE TABLE IF NOT EXISTS free_runs_daily (
  day TEXT NOT NULL,                 -- YYYY-MM-DD
  identity_id TEXT NOT NULL,
  count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, identity_id)
);
CREATE TABLE IF NOT EXISTS free_runs_global (
  day TEXT PRIMARY KEY,
  count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS payments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  tx_hash TEXT NOT NULL UNIQUE,      -- settlement tx / nonce key
  payer TEXT,
  amount_usd REAL NOT NULL,
  network TEXT NOT NULL,
  identity_id TEXT,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS replay_nonces (
  nonce TEXT PRIMARY KEY,
  used_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS oauth_states (
  state TEXT PRIMARY KEY,
  created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
