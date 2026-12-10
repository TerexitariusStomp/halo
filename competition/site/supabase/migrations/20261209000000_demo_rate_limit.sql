create table if not exists public.demo_request_windows (
  ip_hash text not null,
  window_start timestamptz not null,
  hits integer not null default 0,
  primary key (ip_hash, window_start)
);

alter table public.demo_request_windows enable row level security;
revoke all on public.demo_request_windows from public, anon, authenticated;
grant all on public.demo_request_windows to service_role;

create or replace function public.reserve_demo_request(
  p_ip_hash text,
  p_limit integer default 5
)
returns boolean
language plpgsql
security definer
set search_path = public
as $$
declare
  bucket timestamptz;
  request_count integer;
begin
  if length(p_ip_hash) <> 64 or p_limit < 1 or p_limit > 10 then
    return false;
  end if;

  bucket := to_timestamp(floor(extract(epoch from clock_timestamp()) / 600) * 600);
  insert into public.demo_request_windows (ip_hash, window_start, hits)
  values (p_ip_hash, bucket, 1)
  on conflict (ip_hash, window_start)
  do update set hits = public.demo_request_windows.hits + 1
  returning hits into request_count;

  if mod(extract(epoch from clock_timestamp())::bigint, 100) = 0 then
    delete from public.demo_request_windows
    where window_start < clock_timestamp() - interval '1 day';
  end if;

  return request_count <= p_limit;
end;
$$;

revoke all on function public.reserve_demo_request(text, integer) from public, anon, authenticated;
grant execute on function public.reserve_demo_request(text, integer) to service_role;
