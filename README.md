# phaseloom v0.7.0

| Component | Module | Mechanism |
| --- | --- | --- |
| Graph & Coloring | `src/graph.rs` | Streaming GSET loader, `UnitDeg4` / `Csr`, BFS 2-color + greedy `k`-color vertex partition, `ChaCha8Rng` 2D/3D torus generator |
| `S1` Dynamics | `src/s1.rs` | `u16` `W=8` NEON/portable multi-color vertex Gauss-Seidel, branchless fused 8-lane `Bisector64` + NEON 8x8 transpose |
| `S3` Dynamics | `src/s3.rs` | `f32` `W=8` projective retraction (`R % 8 == 0`) + `f64` `W=2`/`W=4` `Exp`-map NEON/portable multi-color vertex Gauss-Seidel, `EmergentPlane` 4x4 Jacobi + Householder |
| MSC Baseline | `src/msc.rs` | 64-way bit-parallel Checkerboard MSC Metropolis, `Binomial(64, p)` + Bernoulli64 sampler, 64x64 delta-swap transpose |
| Cluster Exchange | `src/rgcx.rs` | Exact Lemma 1 `pair_exchange`, `Butterfly2` (`O(R log R)`) / `All` wavefront, `ScratchPool` |
| 2D Torus Certifier | `src/torus_cert.rs` | `warpblossom` dual MWPM (`m2` multi-core tile-fusion + `m3` incremental shifted-seam warm-start), Manhattan routing, 50/50 shifted-seam warm-start |
| KW Planar Windows | `src/kw_window.rs` | Khoshbakht-Weigel `(W-2)x(H-2)` shifted planar MWPM windows with `warpblossom` `m3` incremental dual warm-start |
| Bit-Packed Torus | `src/bit_torus.rs` | Bit-packed `+-1` 2D torus certification via `warpblossom` `m2`+`m3` and `PLDC0001` zero-trust certificate bundle writer |
| Certificate Verifier | `src/bin/verify_torus_cert.rs` | Standalone zero-trust verifier (zero solver imports) checking SHA-256 digests, primal `Cut(s)`, and Edmonds dual feasibility |
| Auto-Router | `src/profile.rs` | Topology classifier (`SignedTorus2D`, `WeightedBimodal2D`, `Bipartite3D`, `GeneralSparse`) |
| Batch Solver | `src/solver.rs` | `Inside` / `Trials` parallelism, 4 GiB RAM guard, unbiased checkpoint curve |
| Contract CI | `tests/repo_contract.rs` | Zero comments, zero local paths, clean-room boundary |

## CLI

```sh
cargo test --offline
cargo clippy --offline --all-targets -- -D warnings
cargo build --offline --release

phaseloom solve <graph.txt> [--kernel auto|s1|s3|metropolis-msc] [--trials 8] [--json-out report.json]
phaseloom profile <graph.txt> [--json]
phaseloom certify <graph.txt> [--attempts 1] [--kw-windows 6] [--cores N] [--json]
phaseloom torus-cert --width 1000 --height 1000 --seed 1 [--kw-windows 6] [--cores N] [--emit-cert-bundle <dir>] [--json-out report.json]
phaseloom generate-torus --dim 2 --length 100 --seed 1 --out torus_100.txt
verify_torus_cert <bundle_dir>
```

Machine-readable specification: `spec.json`, `applications.json`, `roadmap.json`, `ftlc_port_spec.json`.
