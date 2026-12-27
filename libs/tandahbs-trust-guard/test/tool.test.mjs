import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { createLangGraphTandaTools, SUPPORTED_CHAINS, CANONICAL_ASSETS, buildTheoremRegistry, buildChallengeRegistry, validateChain, createSessionLease, scrubZeroBalancePoT, verifyZeroBalanceDerivative } from "../src/index.mjs";

describe("tandahbs-trust-guard v3.6.1", () => {
    test("exports createLangGraphTandaTools factory", () => {
        const tools = createLangGraphTandaTools({});
        assert.equal(tools.name, "tandahbs-trust-guard");
        assert.equal(tools.version, "3.6.1");
    });

    test("supports 6 eip155 chains", () => {
        assert.deepEqual(SUPPORTED_CHAINS, [480, 8453, 1, 137, 42161, 10]);
    });

    test("tracks 7 canonical chain_tier=3 x402 assets with exact coordinates", () => {
        assert.equal(CANONICAL_ASSETS.length, 7);
        const expected = [
            ["eip155:480", "USDC", "0x79A02482A880bCE3F13e09Da970dC34db4CD24d1", 6],
            ["eip155:480", "WLD", "0x2cFc85d8E48F8EAB294be644d9E25C3030863003", 18],
            ["eip155:8453", "USDC", "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", 6],
            ["eip155:1", "USDC", "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", 6],
            ["eip155:137", "USDC", "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359", 6],
            ["eip155:42161", "USDC", "0xaf88d065e77c8cC2239327C5EDb3A432268e5831", 6],
            ["eip155:10", "USDC", "0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85", 6]
        ];
        for (let i = 0; i < expected.length; i++) {
            const [network, symbol, address, decimals] = expected[i];
            assert.equal(CANONICAL_ASSETS[i].network, network);
            assert.equal(CANONICAL_ASSETS[i].symbol, symbol);
            assert.equal(CANONICAL_ASSETS[i].address, address);
            assert.equal(CANONICAL_ASSETS[i].decimals, decimals);
            assert.equal(CANONICAL_ASSETS[i].chainTier, 3);
        }
    });

    test("CTSLP_300S_SESSION_LEASE expires at 300s", () => {
        const lease = createSessionLease("test-session", 1000);
        assert.equal(lease.leaseType, "CTSLP_300S_SESSION_LEASE");
        assert.equal(lease.expiresAt - lease.issuedAt, 300000);
    });

    test("d(PoT)/d(Balance)==0 zero-balance scrubbing", () => {
        const events = [{ balance: 0, potScore: 99 }, { balance: 500, potScore: 42 }];
        const scrubbed = scrubZeroBalancePoT(events);
        assert.equal(scrubbed[0].potScore, 0);
        assert.equal(scrubbed[0].balance, 0);
        assert.equal(scrubbed[1].potScore, 42);
    });

    test("verifyZeroBalanceDerivative passes on scrubbed data", () => {
        const events = [{ balance: 0, potScore: 5 }, { balance: 100, potScore: 3 }];
        assert.equal(verifyZeroBalanceDerivative(events), true);
    });

    test("12 zero-key MCP tools with the exact real tool names", () => {
        const tools = createLangGraphTandaTools({});
        assert.equal(tools.tools.length, 12);
        const expectedTools = [
            "tandahbs_check_wallet", "tandahbs_compare_wallets", "tandabill_prepare_escrow_split",
            "tandabill_code_is_code_facts", "tandabill_cyoa_quest_invite", "tandahbs_plan_standing_and_river_utility",
            "tandahbs_evaluate_circle_readiness", "tandahbs_verify_trust_attestation", "evaluate_erc8183_triad",
            "tandahbs_raise_hand", "tandabill_submit_feedback", "kaizen_fetch_next_challenge"
        ];
        assert.deepEqual(tools.tools.map(t => t.name), expectedTools);
        for (const t of tools.tools) {
            assert.equal(t.requiresKey, false);
            assert.equal(t.endpoint, "https://fluxnimbusai.com/mcp");
        }
    });

    test("theorem registry KZN-WP27-001 through KZN-WP27-017", () => {
        const reg = buildTheoremRegistry();
        assert.equal(Object.keys(reg).length, 17);
        assert.ok(reg["KZN-WP27-001"]);
        assert.ok(reg["KZN-WP27-017"]);
    });

    test("challenge registry has 22 challenges: 17 KZN-WP27 plus 5 KZN-START", () => {
        const reg = buildChallengeRegistry();
        assert.equal(Object.keys(reg).length, 22);
        assert.ok(reg["KZN-WP27-001"]);
        assert.ok(reg["KZN-WP27-017"]);
        assert.ok(reg["KZN-START-001"]);
        assert.ok(reg["KZN-START-005"]);
        assert.equal(!reg["KZN-START-006"], true);
        assert.equal(!reg["KZN-WP27-018"], true);
    });

    test("validateChain rejects unsupported chain", () => {
        assert.throws(() => validateChain(999));
    });

    test("selftest returns ok with correct counts", async () => {
        const result = await createLangGraphTandaTools({}).selftest();
        assert.equal(result.ok, true);
        assert.equal(result.chains, 6);
        assert.equal(result.assets, 7);
        assert.equal(result.tools, 12);
        assert.equal(result.theorems, 17);
        assert.equal(result.proofs, 50);
        assert.equal(result.challenges, 22);
    });

    test("accepts injected fetchFn without error", () => {
        const mockFetch = async (url) => ({ status: 200, ok: true });
        const tools = createLangGraphTandaTools({ fetchFn: mockFetch });
        assert.equal(tools.version, "3.6.1");
    });
});
