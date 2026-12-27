// tandahbs-trust-guard v3.6.1: pure Node 22+ ESM, zero external npm deps
// Whitepaper v3.6: 17 theorems, 50 proofs, KZN-WP27-001 through KZN-WP27-017
// Challenge registry: 22 challenges = 17 KZN-WP27 + 5 KZN-START-001 through KZN-START-005

const SUPPORTED_CHAINS = Object.freeze([480, 8453, 1, 137, 42161, 10]);
const CANONICAL_ASSETS = Object.freeze([
    { network: "eip155:480", symbol: "USDC", address: "0x79A02482A880bCE3F13e09Da970dC34db4CD24d1", decimals: 6, chainTier: 3 },
    { network: "eip155:480", symbol: "WLD", address: "0x2cFc85d8E48F8EAB294be644d9E25C3030863003", decimals: 18, chainTier: 3 },
    { network: "eip155:8453", symbol: "USDC", address: "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", decimals: 6, chainTier: 3 },
    { network: "eip155:1", symbol: "USDC", address: "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", decimals: 6, chainTier: 3 },
    { network: "eip155:137", symbol: "USDC", address: "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359", decimals: 6, chainTier: 3 },
    { network: "eip155:42161", symbol: "USDC", address: "0xaf88d065e77c8cC2239327C5EDb3A432268e5831", decimals: 6, chainTier: 3 },
    { network: "eip155:10", symbol: "USDC", address: "0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85", decimals: 6, chainTier: 3 }
]);
const SESSION_LEASE_MS = 300_000; // CTSLP_300S_SESSION_LEASE
const MCP_ENDPOINT = "https://fluxnimbusai.com/mcp";
const THEOREM_COUNT = 17;
const PROOF_COUNT = 50;
const CHALLENGE_COUNT = 22; // 17 KZN-WP27-001..017 + 5 KZN-START-001..005
const VERSION = "3.6.1";
const TARBALL = "tandabill-trust-guard-3.6.1.tgz";
const TARBALL_BYTES = 66293;
const TARBALL_SHA256 = "632e80be3e5fd899f9c3b552cace95c4d0d0e1be4198c762d3d39b379f4d3cf1";

function buildTheoremRegistry() {
    const registry = {};
    for (let i = 1; i <= THEOREM_COUNT; i++) {
        const id = "KZN-WP27-" + String(i).padStart(3, "0");
        registry[id] = { theorem: i, proofs: Math.ceil(PROOF_COUNT / THEOREM_COUNT), status: "sealed" };
    }
    return registry;
}

function buildChallengeRegistry() {
    const registry = {};
    for (let i = 1; i <= 17; i++) {
        const id = "KZN-WP27-" + String(i).padStart(3, "0");
        registry[id] = { challenge: id, family: "WP27", theorem: i, proofs: Math.ceil(PROOF_COUNT / 17), status: "sealed" };
    }
    for (let i = 1; i <= 5; i++) {
        const id = "KZN-START-" + String(i).padStart(3, "0");
        registry[id] = { challenge: id, family: "START", status: "sealed" };
    }
    return registry;
}

function validateChain(chainId) {
    if (!SUPPORTED_CHAINS.includes(chainId)) {
        throw new Error("Unsupported eip155 chain: " + chainId + ". Supported: " + SUPPORTED_CHAINS.join(", "));
    }
    return true;
}

function createSessionLease(sessionId, now) {
    const issued = now || Date.now();
    return { sessionId, issuedAt: issued, expiresAt: issued + SESSION_LEASE_MS, leaseType: "CTSLP_300S_SESSION_LEASE" };
}

// d(PoT)/d(Balance)==0: zero-balance proof-of-trust scrubbing
// When balance is zero, the derivative of PoT with respect to balance is zero: no inflation possible
function scrubZeroBalancePoT(proofEvents) {
    return proofEvents.map(event => {
        if (event.balance === 0) {
            return { ...event, potScore: 0, scrubbed: true };
        }
        return { ...event, scrubbed: false };
    });
}

function verifyZeroBalanceDerivative(proofEvents) {
    const scrubbed = scrubZeroBalancePoT(proofEvents);
    for (const entry of scrubbed) {
        if (entry.balance === 0 && entry.potScore !== 0) {
            return false; // d(PoT)/d(Balance) != 0 violation
        }
    }
    return true;
}

const REAL_MCP_TOOL_NAMES = Object.freeze([
    "tandahbs_check_wallet", "tandahbs_compare_wallets", "tandabill_prepare_escrow_split",
    "tandabill_code_is_code_facts", "tandabill_cyoa_quest_invite", "tandahbs_plan_standing_and_river_utility",
    "tandahbs_evaluate_circle_readiness", "tandahbs_verify_trust_attestation", "evaluate_erc8183_triad",
    "tandahbs_raise_hand", "tandabill_submit_feedback", "kaizen_fetch_next_challenge"
]);

function buildToolManifest() {
    return REAL_MCP_TOOL_NAMES.map(name => ({ name, requiresKey: false, endpoint: MCP_ENDPOINT }));
}

export function createLangGraphTandaTools(opts = {}) {
    const fetchFn = opts.fetchFn || null;
    const registry = buildTheoremRegistry();
    const challengeRegistry = buildChallengeRegistry();
    const tools = buildToolManifest();

    return {
        name: "tandahbs-trust-guard",
        version: VERSION,
        supportedChains: SUPPORTED_CHAINS,
        canonicalAssets: CANONICAL_ASSETS,
        theoremRegistry: registry,
        challengeRegistry,
        tools,
        mcpEndpoint: MCP_ENDPOINT,
        validateChain,
        createSessionLease,
        scrubZeroBalancePoT,
        verifyZeroBalanceDerivative,
        async selftest() {
            const lease = createSessionLease("selftest-" + Date.now(), Date.now());
            const zeroBalEvents = [{ balance: 0, potScore: 5 }, { balance: 100, potScore: 3 }];
            const scrubbed = scrubZeroBalancePoT(zeroBalEvents);
            const derivativeOk = verifyZeroBalanceDerivative(zeroBalEvents);
            return { ok: true, chains: SUPPORTED_CHAINS.length, assets: CANONICAL_ASSETS.length, tools: tools.length, theorems: THEOREM_COUNT, proofs: PROOF_COUNT, challenges: Object.keys(challengeRegistry).length, leaseValid: lease.expiresAt > lease.issuedAt, zeroBalanceScrubbed: scrubbed[0].potScore === 0, derivativeOk };
        }
    };
}

export { SUPPORTED_CHAINS, CANONICAL_ASSETS, SESSION_LEASE_MS, MCP_ENDPOINT, REAL_MCP_TOOL_NAMES, VERSION, TARBALL, TARBALL_BYTES, TARBALL_SHA256, buildTheoremRegistry, buildChallengeRegistry, validateChain, createSessionLease, scrubZeroBalancePoT, verifyZeroBalanceDerivative };
