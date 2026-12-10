-- D1 schema for the allocation demo service.
create table if not exists service_state (
  key text primary key,
  value text not null
);

create table if not exists request_windows (
  ip_hash text not null,
  window_start integer not null,
  hits integer not null default 0,
  primary key (ip_hash, window_start)
);

create table if not exists free_runs (
  ip_hash text primary key,
  day text not null,
  used integer not null default 0
);

create table if not exists entitlements (
  id integer primary key autoincrement,
  claim_token_hash text unique not null,
  source text not null,
  runs_total integer not null,
  runs_remaining integer not null,
  created_at text not null default (datetime('now'))
);

create table if not exists run_ledger (
  id integer primary key autoincrement,
  entitlement_id integer,
  ip_hash text,
  kind text not null,
  cost_usd real not null default 0,
  completed integer not null default 0,
  created_at text not null default (datetime('now'))
);

create table if not exists processed_events (
  event_id text primary key,
  created_at text not null default (datetime('now'))
);
