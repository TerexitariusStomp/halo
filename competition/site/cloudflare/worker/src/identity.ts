// Identity: GitHub OAuth + signed sessions + Turnstile. No password storage ever.
export interface EnvIdentity {
  GITHUB_CLIENT_ID?: string;
  GITHUB_CLIENT_SECRET?: string;
  SESSION_SECRET?: string;
  TURNSTILE_SECRET?: string;
  GITHUB_MIN_ACCOUNT_DAYS?: string;
  SITE_ORIGIN?: string;
}

const encoder = new TextEncoder();

async function hmacSign(secret: string, data: string): Promise<string> {
  const key = await crypto.subtle.importKey("raw", encoder.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, encoder.encode(data));
  return btoa(String.fromCharCode(...new Uint8Array(sig))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export async function createSessionToken(secret: string, identityId: string): Promise<string> {
  const payload = `${identityId}.${Date.now()}`;
  return `${payload}.${await hmacSign(secret, payload)}`;
}

export async function verifySessionToken(secret: string, token: string): Promise<string | null> {
  const parts = token.split(".");
  if (parts.length < 3) return null;
  const sig = parts.pop()!;
  const payload = parts.join(".");
  const expected = await hmacSign(secret, payload);
  if (sig !== expected) return null;
  const ts = parseInt(parts[parts.length - 1], 10);
  if (Date.now() - ts > 30 * 24 * 3600 * 1000) return null;
  return parts.slice(0, -1).join(".");
}

export function sessionFromCookie(request: Request): string | null {
  const cookie = request.headers.get("cookie") || "";
  const m = cookie.match(/(?:^|;\s*)halo_session=([^;]+)/);
  return m ? decodeURIComponent(m[1]) : null;
}

export async function getSessionIdentity(request: Request, env: EnvIdentity): Promise<string | null> {
  if (!env.SESSION_SECRET) return null;
  const token = sessionFromCookie(request);
  if (!token) return null;
  return verifySessionToken(env.SESSION_SECRET, token);
}

export function randomId(bytes = 24): string {
  const arr = new Uint8Array(bytes);
  crypto.getRandomValues(arr);
  return Array.from(arr, (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function verifyTurnstile(env: EnvIdentity, token: string | null, ip: string | null): Promise<boolean> {
  if (!env.TURNSTILE_SECRET) return true; // not configured => open (dev)
  if (!token) return false;
  const form = new URLSearchParams();
  form.set("secret", env.TURNSTILE_SECRET);
  form.set("response", token);
  if (ip) form.set("remoteip", ip);
  const res = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", { method: "POST", body: form });
  if (!res.ok) return false;
  const data: any = await res.json();
  return !!data.success;
}
