// x402 v2 payment verification via facilitator — manual implementation of the spec flow.
// USDC on Base: 0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913
const USDC_BASE = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913";
const NETWORK = "base";

export interface EnvPayment {
  PAY_TO_ADDRESS?: string;
  RUN_PRICE_USD?: string;          // e.g. "0.25"
  X402_FACILITATOR_URL?: string;   // primary facilitator
  X402_FACILITATOR_FALLBACK?: string;
  X402_TESTNET?: string;           // "1" => base-sepolia
}

export function paymentRequirements(env: EnvPayment, resourceUrl: string, description: string) {
  const testnet = env.X402_TESTNET === "1";
  const price = parseFloat(env.RUN_PRICE_USD || "0.25");
  const atomic = Math.round(price * 1e6).toString(); // USDC has 6 decimals
  const requirements = {
    scheme: "exact",
    network: testnet ? "base-sepolia" : NETWORK,
    maxAmountRequired: atomic,
    resource: resourceUrl,
    description,
    mimeType: "application/json",
    payTo: env.PAY_TO_ADDRESS || "",
    maxTimeoutSeconds: 300,
    asset: testnet ? "0x036CbD53842c5426634e7929541eC2318f3dCF7e" : USDC_BASE,
    extra: { name: "USD Coin", version: "2" },
  };
  return {
    x402Version: testnet ? 1 : 1,
    error: "Payment required to run the allocation model",
    accepts: [requirements],
  };
}

function b64encode(obj: unknown): string {
  return btoa(JSON.stringify(obj));
}

export function paymentRequiredHeaders(env: EnvPayment, resourceUrl: string, description: string) {
  const pr = paymentRequirements(env, resourceUrl, description);
  return { "PAYMENT-REQUIRED": b64encode(pr) };
}

export function decodePaymentSignature(header: string): any | null {
  try { return JSON.parse(atob(header)); } catch { return null; }
}

async function facilitatorCall(baseUrl: string, path: string, body: unknown): Promise<any> {
  const res = await fetch(baseUrl.replace(/\/$/, "") + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`facilitator ${path} HTTP ${res.status}`);
  return res.json();
}

// Verify a payment payload with failover; verify-only on fallback, fail closed on error.
export async function verifyPayment(env: EnvPayment, payload: unknown, resourceUrl: string, description: string) {
  const requirements = paymentRequirements(env, resourceUrl, description).accepts[0];
  const body = { paymentPayload: payload, paymentRequirements: requirements };
  const primary = env.X402_FACILITATOR_URL || "https://x402.org/facilitator";
  const fallback = env.X402_FACILITATOR_FALLBACK || "";
  try {
    const v = await facilitatorCall(primary, "/verify", body);
    return { valid: !!v.isValid, reason: v.invalidReason || null, payer: v.payer || null, facilitator: "primary" };
  } catch (e) {
    if (!fallback) return { valid: false, reason: "facilitator-unavailable", payer: null, facilitator: "none" };
    try {
      const v = await facilitatorCall(fallback, "/verify", body);
      return { valid: !!v.isValid, reason: v.invalidReason || null, payer: v.payer || null, facilitator: "fallback-verify-only" };
    } catch {
      return { valid: false, reason: "facilitator-unavailable", payer: null, facilitator: "none" };
    }
  }
}

// Settle only on the primary facilitator. Fail closed: never serve on settle error.
export async function settlePayment(env: EnvPayment, payload: unknown, resourceUrl: string, description: string) {
  const requirements = paymentRequirements(env, resourceUrl, description).accepts[0];
  const body = { paymentPayload: payload, paymentRequirements: requirements };
  const primary = env.X402_FACILITATOR_URL || "https://x402.org/facilitator";
  const s = await facilitatorCall(primary, "/settle", body);
  return { success: !!s.success, txHash: s.transaction || s.txHash || null, raw: s };
}
