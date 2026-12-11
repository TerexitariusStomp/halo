// Privy token verification: ES256 JWTs validated against Privy's JWKS.
export interface EnvPrivy {
  PRIVY_APP_ID?: string;
  PRIVY_APP_SECRET?: string;
}

let cachedKeys: { keys: any[]; fetchedAt: number } | null = null;

async function getJwks(appId: string): Promise<any[]> {
  if (cachedKeys && Date.now() - cachedKeys.fetchedAt < 3600_000) return cachedKeys.keys;
  // Privy signs per app — the JWKS lives under the app's own path on api.privy.io.
  const res = await fetch(`https://api.privy.io/v1/apps/${appId}/jwks.json`);
  if (!res.ok) throw new Error("jwks-unreachable");
  const data: any = await res.json();
  cachedKeys = { keys: data.keys ?? [], fetchedAt: Date.now() };
  return cachedKeys.keys;
}

function b64urlDecode(input: string): Uint8Array {
  const pad = input.replace(/-/g, "+").replace(/_/g, "/");
  const bin = atob(pad + "=".repeat((4 - (pad.length % 4)) % 4));
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

// Verify a Privy access token; returns the Privy user id (did) or null.
export async function verifyPrivyToken(env: EnvPrivy, token: string): Promise<{ userId: string; email: string | null } | null> {
  try {
    const parts = token.split(".");
    if (parts.length !== 3) return null;
    const header = JSON.parse(new TextDecoder().decode(b64urlDecode(parts[0])));
    const payload = JSON.parse(new TextDecoder().decode(b64urlDecode(parts[1])));
    if (payload.exp && payload.exp * 1000 < Date.now()) return null;
    if (env.PRIVY_APP_ID && payload.aud && payload.aud !== env.PRIVY_APP_ID) return null;
    if (!env.PRIVY_APP_ID) return null;
    const keys = await getJwks(env.PRIVY_APP_ID);
    const jwk = keys.find((k: any) => k.kid === header.kid) ?? keys[0];
    if (!jwk) return null;
    const key = await crypto.subtle.importKey("jwk", jwk, { name: "ECDSA", namedCurve: "P-256" }, false, ["verify"]);
    const sigBytes = b64urlDecode(parts[2]);
    // ES256 signatures in JWT are raw r||s — WebCrypto expects the same format.
    const valid = await crypto.subtle.verify(
      { name: "ECDSA", hash: "SHA-256" }, key, sigBytes,
      new TextEncoder().encode(`${parts[0]}.${parts[1]}`),
    );
    if (!valid) return null;
    const userId = payload.sub;
    if (!userId || typeof userId !== "string") return null;
    return { userId, email: typeof payload.email === "string" ? payload.email : null };
  } catch {
    return null;
  }
}
