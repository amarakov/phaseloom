# phaseloom v0.1

| Component | Module | Mechanism |
| --- | --- | --- |
| Graph & Coloring | `src/graph.rs` | Streaming GSET loader, `UnitDeg4` / `Csr`, BFS 2-color + greedy `k`-color vertex partition, `ChaCha8Rng` 2D/3D torus generator |
| `S1` Dynamics | `src/s1.rs` | `u16` `W=8` NEON/portable multi-color vertex Gauss-Seidel, branchless fused 8-lane `Bisector64` + NEON 8x8 transpose |
| `S3` Dynamics | `src/s3.rs` | `f64` `W=2`/`W=4` NEON/portable multi-color vertex Gauss-Seidel `Exp`-map, `EmergentPlane` 4x4 Jacobi + Householder |
| MSC Baseline | `src/msc.rs` | 64-way bit-parallel Checkerboard MSC Metropolis, `Binomial(64, p)` + Bernoulli64 sampler, 64x64 delta-swap transpose |
| Cluster Exchange | `src/rgcx.rs` | Exact Lemma 1 `pair_exchange`, `Butterfly2` (`O(R log R)`) / `All` wavefront, `ScratchPool` |
| 2D Torus Certifier | `src/torus_cert.rs` | `fusion-blossom 0.2.12` dual MWPM, 64 MiB stack guard, Manhattan routing, 50/50 shifted-seam warm-start |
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
phaseloom certify <graph.txt> [--attempts 1] [--json]
phaseloom generate-torus --dim 2 --length 100 --seed 1 --out torus_100.txt
```

Machine-readable specification: `spec.json`, `applications.json`, `roadmap.json`.
