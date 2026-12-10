// Self-hosted x402 v2 verification and settlement — no external facilitator.
// Uses viem for EIP-3009 signature recovery and on-chain settlement.
import { recoverTypedDataAddress, createWalletClient, createPublicClient, http, hexToSignature, type Hex } from "viem";
import { base, baseSepolia } from "viem/chains";
import { privateKeyToAccount } from "viem/accounts";

const USDC_BASE = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913" as const;
const USDC_BASE_SEPOLIA = "0x036CbD53842c5426634e7929541eC2318f3dCF7e" as const;

export interface EnvPayment {
  PAY_TO_ADDRESS?: string;
  RUN_PRICE_USD?: string;
  X402_FACILITATOR_URL?: string;
  X402_FACILITATOR_FALLBACK?: string;
  X402_TESTNET?: string;
  GAS_HOT_PRIVATE_KEY?: string;
  BASE_RPC_URL?: string;
  BASE_RPC_FALLBACK?: string;
}

function isTestnet(env: EnvPayment) { return env.X402_TESTNET === "1"; }
function chainConfig(env: EnvPayment) {
  return isTestnet(env)
    ? { chain: baseSepolia, usdc: USDC_BASE_SEPOLIA, network: "eip155:84532", domainName: "USDC" }
    : { chain: base, usdc: USDC_BASE, network: "eip155:8453", domainName: "USD Coin" };
}

export function paymentRequirements(env: EnvPayment, resourceUrl: string, description: string) {
  const cfg = chainConfig(env);
  const price = parseFloat(env.RUN_PRICE_USD || "0.25");
  const atomic = Math.round(price * 1e6).toString();
  const requirements = {
    scheme: "exact",
    network: cfg.network,
    maxAmountRequired: atomic,
    resource: resourceUrl,
    description,
    mimeType: "application/json",
    payTo: env.PAY_TO_ADDRESS || "",
    maxTimeoutSeconds: 300,
    asset: cfg.usdc,
    extra: { name: cfg.domainName, version: "2" },
  };
  return { x402Version: 2, error: "Payment required to run the allocation model", accepts: [requirements] };
}

export function paymentRequiredHeaders(env: EnvPayment, resourceUrl: string, description: string) {
  return { "PAYMENT-REQUIRED": btoa(JSON.stringify(paymentRequirements(env, resourceUrl, description))) };
}

export function decodePaymentSignature(header: string): any | null {
  try { return JSON.parse(atob(header)); } catch { return null; }
}

const TRANSFER_TYPES = {
  TransferWithAuthorization: [
    { name: "from", type: "address" },
    { name: "to", type: "address" },
    { name: "value", type: "uint256" },
    { name: "validAfter", type: "uint256" },
    { name: "validBefore", type: "uint256" },
    { name: "nonce", type: "bytes32" },
  ],
} as const;

// Verify locally: signature recovery + constraint checks + best-effort on-chain balance check.
export async function verifyPayment(env: EnvPayment, payload: any, resourceUrl: string, description: string) {
  const cfg = chainConfig(env);
  try {
    const inner = payload?.payload ?? payload;
    const auth = inner?.authorization;
    const sigHex = (inner?.signature ?? payload?.signature) as Hex | undefined;
    if (!auth || !sigHex) return { valid: false, reason: "malformed-payload", payer: null, facilitator: "self" };

    const expected = paymentRequirements(env, resourceUrl, description).accepts[0];
    if ((payload?.network ?? inner?.network ?? expected.network) !== cfg.network) {
      return { valid: false, reason: "wrong-network", payer: null, facilitator: "self" };
    }
    const payTo = (env.PAY_TO_ADDRESS || "").toLowerCase();
    if (!payTo || String(auth.to).toLowerCase() !== payTo) {
      return { valid: false, reason: "wrong-recipient", payer: null, facilitator: "self" };
    }
    if (BigInt(auth.value) < BigInt(expected.maxAmountRequired)) {
      return { valid: false, reason: "underpayment", payer: null, facilitator: "self" };
    }
    const now = BigInt(Math.floor(Date.now() / 1000));
    if (BigInt(auth.validAfter) > now) return { valid: false, reason: "not-yet-valid", payer: null, facilitator: "self" };
    if (BigInt(auth.validBefore) < now) return { valid: false, reason: "expired", payer: null, facilitator: "self" };

    const recovered = await recoverTypedDataAddress({
      domain: { name: cfg.domainName, version: "2", chainId: cfg.chain.id, verifyingContract: cfg.usdc },
      types: TRANSFER_TYPES,
      primaryType: "TransferWithAuthorization",
      message: {
        from: auth.from, to: auth.to, value: BigInt(auth.value),
        validAfter: BigInt(auth.validAfter), validBefore: BigInt(auth.validBefore), nonce: auth.nonce,
      },
      signature: sigHex,
    });
    if (recovered.toLowerCase() !== String(auth.from).toLowerCase()) {
      return { valid: false, reason: "signature-mismatch", payer: null, facilitator: "self" };
    }

    // Best-effort balance check; RPC outage does not block (settlement is the final guard).
    try {
      const client = createPublicClient({ chain: cfg.chain, transport: http(env.BASE_RPC_URL) });
      const balance = await client.readContract({
        address: cfg.usdc, abi: [{ name: "balanceOf", type: "function", stateMutability: "view", inputs: [{ type: "address" }], outputs: [{ type: "uint256" }] }] as const,
        functionName: "balanceOf", args: [auth.from as Hex],
      }) as bigint;
      if (balance < BigInt(auth.value)) return { valid: false, reason: "insufficient-balance", payer: null, facilitator: "self" };
    } catch { /* RPC outage tolerated */ }

    return { valid: true, reason: null, payer: String(auth.from), facilitator: "self" };
  } catch {
    return { valid: false, reason: "verification-error", payer: null, facilitator: "self" };
  }
}

const TRANSFER_ABI = [{
  name: "transferWithAuthorization", type: "function", stateMutability: "nonpayable",
  inputs: [
    { name: "from", type: "address" }, { name: "to", type: "address" }, { name: "value", type: "uint256" },
    { name: "validAfter", type: "uint256" }, { name: "validBefore", type: "uint256" }, { name: "nonce", type: "bytes32" },
    { name: "v", type: "uint8" }, { name: "r", type: "bytes32" }, { name: "s", type: "bytes32" },
  ],
  outputs: [],
}] as const;

// Settle by broadcasting the buyer's pre-signed authorization; our hot key pays gas only.
export async function settlePayment(env: EnvPayment, payload: any, resourceUrl: string, description: string) {
  if (!env.GAS_HOT_PRIVATE_KEY) throw new Error("settlement not configured");
  const cfg = chainConfig(env);
  const inner = payload?.payload ?? payload;
  const auth = inner?.authorization;
  const sigHex = (inner?.signature ?? payload?.signature) as Hex;
  const { v, r, s } = hexToSignature(sigHex);
  const account = privateKeyToAccount(env.GAS_HOT_PRIVATE_KEY as Hex);
  const client = createWalletClient({ account, chain: cfg.chain, transport: http(env.BASE_RPC_URL) });
  const hash = await client.writeContract({
    address: cfg.usdc, abi: TRANSFER_ABI, functionName: "transferWithAuthorization",
    args: [auth.from, auth.to, BigInt(auth.value), BigInt(auth.validAfter), BigInt(auth.validBefore), auth.nonce, Number(v), r, s],
  });
  return { success: true, txHash: hash, raw: { chain: cfg.network } };
}
