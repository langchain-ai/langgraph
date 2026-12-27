# tandahbs-trust-guard

TandaHBS Trust Guard v3.6.1 LangGraph tools package. Pure Node 22+ ESM, zero external npm dependencies at runtime.

## Capabilities:
- createLangGraphTandaTools(opts) factory with opts.fetchFn injection
- 6 eip155 chains: 480, 8453, 1, 137, 42161, 10
- 7 canonical chain_tier=3 x402 assets with exact on-chain coordinates (network, symbol, address, decimals)
- CTSLP_300S_SESSION_LEASE: 300 second session lease
- d(PoT)/d(Balance)==0 zero-balance proof-of-trust scrubbing: no PoT inflation on empty accounts
- 12 zero-key MCP tools served at https://fluxnimbusai.com/mcp
- Whitepaper v3.6: 17 theorems, 50 proofs
- Challenge registry: 22 challenges (KZN-WP27-001 through KZN-WP27-017, plus KZN-START-001 through KZN-START-005)

## Cold Install:
    npm install https://github.com/FluxNimbusAi/tanda/releases/download/trust-guard-v3.6.1/tandabill-trust-guard-3.6.1.tgz && npx trust-guard selftest

After cold install, run the self test without re-resolving packages:

    npx.cmd --no-install trust-guard selftest

## Artifact Digest:
- File size: 66293 bytes
- SHA-256: 632e80be3e5fd899f9c3b552cace95c4d0d0e1be4198c762d3d39b379f4d3cf1

## Theorem Registry (KZN-WP27):
KZN-WP27-001 through KZN-WP27-017: 17 theorems, 50 proofs total.

## License: MIT
