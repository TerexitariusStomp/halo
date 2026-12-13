-- Per-visitor daily chat message quota for the general chat endpoint.
create table if not exists chat_usage (
  ip_hash text primary key,
  day text not null,
  used integer not null default 0
);
