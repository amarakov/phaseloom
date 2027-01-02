#![cfg(feature = "torus-cert")]
use phaseloom::graph::{generate_torus_edges, Graph, TorusDim, VertexColoring};
use phaseloom::kw_window::{solve_planar_window, TorusWindowGrid};
use phaseloom::msc::{FastXoshiro256Pp, MscAcceptParams, MscBatchState, MscBipartiteGraph};
use phaseloom::profile::{
    BackendCapabilities, GraphFacts, GraphProfile, KernelKind, ParallelMode, RecognizedTopology,
    RoutingPolicy, SolveConfig, TopologyClass,
};
use phaseloom::rgcx::RgcxReplica;
use phaseloom::solver::{run_solve_batch, BatchRunOptions};
use phaseloom::torus_cert::{
    certify_torus_graph, certify_torus_graph_with_dims, detect_signed_torus_dimensions,
    project_mwpm_seam_spins,
};

fn build_rect_torus_edges(width: usize, height: usize, seed: u64) -> Vec<(u32, u32, i32)> {
    let mut rng = FastXoshiro256Pp::seed_from_u64(seed);
    let mut edges = Vec::with_capacity(2 * width * height);
    for y in 0..height {
        let ny = if y + 1 == height { 0 } else { y + 1 };
        for x in 0..width {
            let nx = if x + 1 == width { 0 } else { x + 1 };
            let u = y * width + x;
            for v in [y * width + nx, ny * width + x] {
                let w = if (rng.next_u64() & 1) == 0 { 1i32 } else { -1i32 };
                let (a, b) = if u < v {
                    (u as u32, v as u32)
                } else {
                    (v as u32, u as u32)
                };
                edges.push((a, b, w));
            }
        }
    }
    edges
}

#[test]
fn degenerate_weighted_graphs_are_not_misclassified_as_2d_lattice() {
    let g_two_node = Graph::from_edges(2, vec![(0, 1, 2)]).unwrap();
    let vc_two = VertexColoring::compute(&g_two_node);
    let facts_two = GraphFacts::measure(&g_two_node, &vc_two);
    let rec_two = RecognizedTopology::recognize(&g_two_node);
    assert_eq!(rec_two, RecognizedTopology::None);
    assert!(!rec_two.is_validated_periodic());
    assert_eq!(facts_two.num_nodes, 2);
    assert_eq!(facts_two.min_degree, 1);
    assert_eq!(facts_two.max_degree, 1);
    assert_eq!(
        RoutingPolicy::classify(&facts_two, rec_two),
        TopologyClass::GeneralSparse
    );
    let p_two = GraphProfile::analyze(&g_two_node, &vc_two);
    assert_eq!(p_two.topology, TopologyClass::GeneralSparse);

    let g_path = Graph::from_edges(4, vec![(0, 1, 2), (1, 2, -2), (2, 3, 2)]).unwrap();
    let vc_path = VertexColoring::compute(&g_path);
    let p_path = GraphProfile::analyze(&g_path, &vc_path);
    assert_eq!(p_path.topology, TopologyClass::GeneralSparse);

    let g_star = Graph::from_edges(5, vec![(0, 1, 3), (0, 2, -3), (0, 3, 3), (0, 4, -3)]).unwrap();
    let vc_star = VertexColoring::compute(&g_star);
    let p_star = GraphProfile::analyze(&g_star, &vc_star);
    assert_eq!(p_star.topology, TopologyClass::GeneralSparse);

    let g_iso = Graph::from_edges(6, vec![(0, 1, 2), (1, 2, -2), (2, 0, 2)]).unwrap();
    let vc_iso = VertexColoring::compute(&g_iso);
    let p_iso = GraphProfile::analyze(&g_iso, &vc_iso);
    assert_eq!(p_iso.topology, TopologyClass::GeneralSparse);

    let g_cycle4 = Graph::from_edges(4, vec![(0, 1, 2), (1, 2, -1), (2, 3, -2), (3, 0, 1)]).unwrap();
    let vc_cycle4 = VertexColoring::compute(&g_cycle4);
    let p_cycle4 = GraphProfile::analyze(&g_cycle4, &vc_cycle4);
    assert_eq!(p_cycle4.recognized_topology(), RecognizedTopology::None);
    assert_eq!(p_cycle4.topology, TopologyClass::WeightedBimodal2D);
}

#[test]
fn profile_decomposition_json_compat_and_routing_policy_guards() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 17).unwrap();
    let g = Graph::from_edges(n, edges).unwrap();
    let vc = VertexColoring::compute(&g);
    let facts = GraphFacts::measure(&g, &vc);
    let recognized = RecognizedTopology::recognize(&g);
    let caps = BackendCapabilities::from_graph(&g, &facts, recognized);
    let prof = GraphProfile::analyze(&g, &vc);

    assert_eq!(
        recognized,
        RecognizedTopology::SignedTorus2D {
            width: 8,
            height: 8
        }
    );
    assert!(recognized.is_validated_periodic());
    assert_eq!(recognized.signed_torus_2d(), Some((8, 8)));
    assert_eq!(prof.facts(), facts);
    assert_eq!(prof.recognized_topology(), recognized);
    assert_eq!(prof, GraphProfile::from_facts_and_topology(facts.clone(), prof.topology));
    assert!(caps.torus_certification_eligible);
    assert!(caps.packed_msc_eligible);
    assert!(caps.unit_deg4_fast_path);

    let json = serde_json::to_string(&prof).unwrap();
    let roundtrip: GraphProfile = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, prof);

    let cfg_via_policy = RoutingPolicy::route(&facts, recognized, &caps, true);
    let cfg_via_profile = SolveConfig::auto_for(&prof, true);
    assert_eq!(cfg_via_policy, cfg_via_profile);
    assert!(cfg_via_policy.certify_torus);
    assert!(cfg_via_policy.warm_start_mwpm);

    let mut fielded_facts = facts.clone();
    fielded_facts.has_fields = true;
    fielded_facts.nonzero_fields = 1;
    fielded_facts.field_min = 0;
    fielded_facts.field_max = 1;
    let fake_profile = GraphProfile::from_facts_and_topology(
        fielded_facts.clone(),
        TopologyClass::SignedTorus2D {
            width: 8,
            height: 8,
        },
    );
    assert_eq!(fake_profile.recognized_topology(), RecognizedTopology::None);
    let fake_caps = fake_profile.mathematical_capabilities();
    assert!(!fake_caps.torus_certification_eligible);
    assert!(!fake_caps.packed_msc_eligible);
    let fake_cfg = SolveConfig::auto_for(&fake_profile, true);
    assert!(!fake_cfg.certify_torus);
    assert!(!fake_cfg.warm_start_mwpm);

    for (w, h, num_nodes, num_edges, min_deg, max_deg, unit_weights) in [
        (2usize, 8usize, 16usize, 32usize, 4usize, 4usize, true),
        (8usize, 2usize, 16usize, 32usize, 4usize, 4usize, true),
        (8usize, 8usize, 63usize, 126usize, 4usize, 4usize, true),
        (8usize, 8usize, 64usize, 127usize, 4usize, 4usize, true),
        (8usize, 8usize, 64usize, 128usize, 3usize, 4usize, true),
        (8usize, 8usize, 64usize, 128usize, 4usize, 5usize, true),
        (8usize, 8usize, 64usize, 128usize, 4usize, 4usize, false),
    ] {
        let mut bad_facts = facts.clone();
        bad_facts.num_nodes = num_nodes;
        bad_facts.num_edges = num_edges;
        bad_facts.min_degree = min_deg;
        bad_facts.max_degree = max_deg;
        bad_facts.unit_weights = unit_weights;
        let bad_prof = GraphProfile::from_facts_and_topology(
            bad_facts.clone(),
            TopologyClass::SignedTorus2D {
                width: w,
                height: h,
            },
        );
        assert_eq!(bad_prof.recognized_topology(), RecognizedTopology::None);
        let bad_math_caps = BackendCapabilities::mathematical(
            &bad_facts,
            RecognizedTopology::SignedTorus2D {
                width: w,
                height: h,
            },
        );
        assert!(!bad_math_caps.torus_certification_eligible);
        let bad_cfg = SolveConfig::auto_for(&bad_prof, true);
        assert!(!bad_cfg.certify_torus);
        assert!(!bad_cfg.warm_start_mwpm);
    }
}

#[test]
fn csr_and_unit_deg4_expose_identical_torus_recognition_certification_and_msc() {
    for (width, height, seed) in [(8usize, 8usize, 101u64), (6usize, 4usize, 202u64)] {
        let n = width * height;
        let edges = build_rect_torus_edges(width, height, seed);
        let g_unit = Graph::from_edges(n, edges.clone()).unwrap();
        let g_csr = Graph::from_edges_csr(n, edges).unwrap();

        assert!(g_unit.is_unit_weight_4_regular());
        assert!(g_csr.is_unit_weight_4_regular());
        assert!(g_unit.uses_unit_deg4_storage());
        assert!(!g_csr.uses_unit_deg4_storage());

        assert_eq!(
            detect_signed_torus_dimensions(&g_unit),
            Some((width, height))
        );
        assert_eq!(
            detect_signed_torus_dimensions(&g_csr),
            Some((width, height))
        );

        let vc_unit = VertexColoring::compute(&g_unit);
        let vc_csr = VertexColoring::compute(&g_csr);
        let prof_unit = GraphProfile::analyze(&g_unit, &vc_unit);
        let prof_csr = GraphProfile::analyze(&g_csr, &vc_csr);
        assert_eq!(prof_unit, prof_csr);

        let caps_unit = prof_unit.capabilities(&g_unit);
        let caps_csr = prof_csr.capabilities(&g_csr);
        assert!(caps_unit.torus_certification_eligible);
        assert!(caps_csr.torus_certification_eligible);
        assert!(caps_unit.packed_msc_eligible);
        assert!(caps_csr.packed_msc_eligible);
        assert!(caps_unit.unit_deg4_fast_path);
        assert!(!caps_csr.unit_deg4_fast_path);

        assert_eq!(
            SolveConfig::auto_for(&prof_unit, true),
            SolveConfig::auto_for(&prof_csr, true)
        );
        assert_eq!(
            SolveConfig::auto_for(&prof_unit, false),
            SolveConfig::auto_for(&prof_csr, false)
        );

        let (dec_unit, rep_unit) = certify_torus_graph(&g_unit, 4, seed, false)
            .unwrap()
            .unwrap();
        let (dec_csr, rep_csr) = certify_torus_graph(&g_csr, 4, seed, false)
            .unwrap()
            .unwrap();
        assert_eq!(dec_unit, dec_csr);
        assert_eq!(rep_unit.width(), rep_csr.width());
        assert_eq!(rep_unit.height(), rep_csr.height());
        assert_eq!(rep_unit.prefer_cut_h(), rep_csr.prefer_cut_h());
        assert_eq!(rep_unit.prefer_cut_v(), rep_csr.prefer_cut_v());
        assert_eq!(rep_unit.repaired_h(), rep_csr.repaired_h());
        assert_eq!(rep_unit.repaired_v(), rep_csr.repaired_v());
        assert_eq!(rep_unit.winding(), rep_csr.winding());
        assert_eq!(rep_unit.upper_bound(), rep_csr.upper_bound());
        assert_eq!(
            project_mwpm_seam_spins(&rep_unit, 1, 2),
            project_mwpm_seam_spins(&rep_csr, 1, 2)
        );

        let (dec_dims_unit, _, _) =
            certify_torus_graph_with_dims(&g_unit, Some((width, height)), 1, seed, true, 1, false)
                .unwrap()
                .unwrap();
        let (dec_dims_csr, _, _) =
            certify_torus_graph_with_dims(&g_csr, Some((width, height)), 1, seed, true, 1, false)
                .unwrap()
                .unwrap();
        assert_eq!(dec_dims_unit, dec_dims_csr);
        if width != height {
            assert!(
                certify_torus_graph_with_dims(
                    &g_csr,
                    Some((height, width)),
                    1,
                    seed,
                    true,
                    1,
                    false
                )
                .unwrap()
                .is_none()
            );
        }

        let msc_unit = MscBipartiteGraph::try_from_graph(&g_unit).unwrap();
        let msc_csr = MscBipartiteGraph::try_from_graph(&g_csr).unwrap();
        assert_eq!(msc_unit.num_nodes(), msc_csr.num_nodes());
        assert_eq!(msc_unit.pack_chunk_count(), msc_csr.pack_chunk_count());
        assert_eq!(msc_unit.heap_bytes(), msc_csr.heap_bytes());

        let mut reps_unit: Vec<RgcxReplica<()>> = (0..64)
            .map(|i| {
                let mut rng = FastXoshiro256Pp::seed_from_u64(3000 + i as u64);
                let w = rng.next_u64() & g_unit.last_word_mask();
                let cut = g_unit.calculate_cut_bits(&[w]);
                RgcxReplica::new_for_graph(&g_unit, vec![w], cut, ())
            })
            .collect();
        let mut reps_csr: Vec<RgcxReplica<()>> = reps_unit
            .iter()
            .map(|r| RgcxReplica::new_for_graph(&g_csr, r.bits().to_vec(), r.cut(), ()))
            .collect();

        let mut batch_unit = MscBatchState::new(&msc_unit, 777);
        let mut batch_csr = MscBatchState::new(&msc_csr, 777);
        batch_unit.pack_from_replicas(&msc_unit, g_unit.num_words(), &reps_unit);
        batch_csr.pack_from_replicas(&msc_csr, g_csr.num_words(), &reps_csr);
        let params = MscAcceptParams::new(1.5);
        batch_unit.run_sweeps(&msc_unit, &params, 32, false);
        batch_csr.run_sweeps(&msc_csr, &params, 32, false);
        assert_eq!(
            batch_unit.evaluate_cuts(&msc_unit, false),
            batch_csr.evaluate_cuts(&msc_csr, false)
        );
        batch_unit.quench(&msc_unit, false);
        batch_csr.quench(&msc_csr, false);
        batch_unit.unpack_to_replicas(&msc_unit, g_unit.num_words(), &mut reps_unit);
        batch_csr.unpack_to_replicas(&msc_csr, g_csr.num_words(), &mut reps_csr);
        for (ru, rc) in reps_unit.iter().zip(reps_csr.iter()) {
            assert_eq!(ru.bits(), rc.bits());
        }

        let mut single_unit = [0x0123_4567_89AB_CDEFu64 & g_unit.last_word_mask()];
        let mut single_csr = single_unit;
        let dc_unit = msc_unit.quench_single_bits(&g_unit, &mut single_unit);
        let dc_csr = msc_csr.quench_single_bits(&g_csr, &mut single_csr);
        assert_eq!(dc_unit, dc_csr);
        assert_eq!(single_unit, single_csr);
    }
}

#[test]
fn odd_torus_k44_fielded_torus_and_3d_torus_have_storage_independent_capabilities() {
    let (n_odd, e_odd) = generate_torus_edges(TorusDim::D2, 7, 33).unwrap();
    let g_odd_u = Graph::from_edges(n_odd, e_odd.clone()).unwrap();
    let g_odd_c = Graph::from_edges_csr(n_odd, e_odd).unwrap();
    let p_odd_u = GraphProfile::analyze(&g_odd_u, &VertexColoring::compute(&g_odd_u));
    let p_odd_c = GraphProfile::analyze(&g_odd_c, &VertexColoring::compute(&g_odd_c));
    assert_eq!(p_odd_u, p_odd_c);
    assert_eq!(
        p_odd_u.recognized_topology(),
        RecognizedTopology::SignedTorus2D {
            width: 7,
            height: 7
        }
    );
    let c_odd_u = p_odd_u.capabilities(&g_odd_u);
    let c_odd_c = p_odd_c.capabilities(&g_odd_c);
    assert!(c_odd_u.torus_certification_eligible && c_odd_c.torus_certification_eligible);
    assert!(!c_odd_u.packed_msc_eligible && !c_odd_c.packed_msc_eligible);
    assert!(c_odd_u.unit_deg4_fast_path && !c_odd_c.unit_deg4_fast_path);
    assert!(MscBipartiteGraph::try_from_graph(&g_odd_u).is_err());
    assert!(MscBipartiteGraph::try_from_graph(&g_odd_c).is_err());
    let (d_odd_u, _) = certify_torus_graph(&g_odd_u, 2, 33, false).unwrap().unwrap();
    let (d_odd_c, _) = certify_torus_graph(&g_odd_c, 2, 33, false).unwrap().unwrap();
    assert_eq!(d_odd_u, d_odd_c);

    let mut k44_edges = Vec::new();
    for a in 0..4u32 {
        for b in 4..8u32 {
            let w = if (a + b) % 2 == 0 { 1i32 } else { -1i32 };
            k44_edges.push((a, b, w));
        }
    }
    let g_k44_u = Graph::from_edges(8, k44_edges.clone()).unwrap();
    let g_k44_c = Graph::from_edges_csr(8, k44_edges).unwrap();
    let p_k44_u = GraphProfile::analyze(&g_k44_u, &VertexColoring::compute(&g_k44_u));
    let p_k44_c = GraphProfile::analyze(&g_k44_c, &VertexColoring::compute(&g_k44_c));
    assert_eq!(p_k44_u, p_k44_c);
    assert_eq!(p_k44_u.recognized_topology(), RecognizedTopology::None);
    assert!(!p_k44_u.capabilities(&g_k44_u).torus_certification_eligible);
    assert!(!p_k44_c.capabilities(&g_k44_c).torus_certification_eligible);
    assert!(p_k44_u.capabilities(&g_k44_u).packed_msc_eligible);
    assert!(p_k44_c.capabilities(&g_k44_c).packed_msc_eligible);
    assert!(MscBipartiteGraph::try_from_graph(&g_k44_u).is_ok());
    assert!(MscBipartiteGraph::try_from_graph(&g_k44_c).is_ok());

    let (nf, ef) = generate_torus_edges(TorusDim::D2, 4, 9).unwrap();
    let mut fields = vec![0i32; nf];
    fields[0] = 1;
    let gf_u = Graph::from_edges_and_fields(nf, ef.clone(), fields.clone()).unwrap();
    let gf_c = Graph::from_edges_and_fields_csr(nf, ef, fields).unwrap();
    let pf_u = GraphProfile::analyze(&gf_u, &VertexColoring::compute(&gf_u));
    let pf_c = GraphProfile::analyze(&gf_c, &VertexColoring::compute(&gf_c));
    assert_eq!(pf_u, pf_c);
    assert_eq!(pf_u.recognized_topology(), RecognizedTopology::None);
    assert!(!pf_u.capabilities(&gf_u).torus_certification_eligible);
    assert!(!pf_c.capabilities(&gf_c).torus_certification_eligible);
    assert!(!pf_u.capabilities(&gf_u).packed_msc_eligible);
    assert!(!pf_c.capabilities(&gf_c).packed_msc_eligible);
    assert!(certify_torus_graph(&gf_u, 1, 1, true).unwrap().is_none());
    assert!(certify_torus_graph(&gf_c, 1, 1, true).unwrap().is_none());
    assert!(MscBipartiteGraph::try_from_graph(&gf_u).is_err());
    assert!(MscBipartiteGraph::try_from_graph(&gf_c).is_err());

    let (n3, e3) = generate_torus_edges(TorusDim::D3, 4, 5).unwrap();
    let g3_u = Graph::from_edges(n3, e3.clone()).unwrap();
    let g3_c = Graph::from_edges_csr(n3, e3).unwrap();
    let p3_u = GraphProfile::analyze(&g3_u, &VertexColoring::compute(&g3_u));
    let p3_c = GraphProfile::analyze(&g3_c, &VertexColoring::compute(&g3_c));
    assert_eq!(p3_u, p3_c);
    assert_eq!(p3_u.topology, TopologyClass::Bipartite3D);
    assert_eq!(p3_u.recognized_topology(), RecognizedTopology::None);
    assert!(!p3_u.capabilities(&g3_u).torus_certification_eligible);
    assert!(!p3_c.capabilities(&g3_c).torus_certification_eligible);
}

#[test]
fn csr_and_unit_deg4_match_on_kw_window_and_run_solve_batch() {
    let (n, edges) = generate_torus_edges(TorusDim::D2, 8, 515).unwrap();
    let g_unit = Graph::from_edges(n, edges.clone()).unwrap();
    let g_csr = Graph::from_edges_csr(n, edges).unwrap();

    let wg_unit = TorusWindowGrid::from_graph(&g_unit).unwrap();
    let wg_csr = TorusWindowGrid::from_graph(&g_csr).unwrap();
    let spins = [0x0F0F_3355_AA00_FF01u64 & g_unit.last_word_mask()];

    for &(x0, y0) in &[(0usize, 0usize), (2, 3), (7, 6)] {
        let r_grid_u = wg_unit.solve_window(&g_unit, &spins, x0, y0).unwrap();
        let r_grid_c = wg_csr.solve_window(&g_csr, &spins, x0, y0).unwrap();
        assert_eq!(r_grid_u, r_grid_c);

        let r_fn_u = solve_planar_window(&g_unit, &spins, x0, y0).unwrap();
        let r_fn_c = solve_planar_window(&g_csr, &spins, x0, y0).unwrap();
        assert_eq!(r_fn_u, r_fn_c);
        assert_eq!(r_grid_u, r_fn_u);
    }

    for kernel in [KernelKind::S1, KernelKind::MetropolisMsc] {
        let vc_u = VertexColoring::compute(&g_unit);
        let vc_c = VertexColoring::compute(&g_csr);
        let prof_u = GraphProfile::analyze(&g_unit, &vc_u);
        let prof_c = GraphProfile::analyze(&g_csr, &vc_c);

        let mut cfg_u = SolveConfig::auto_for(&prof_u, true);
        cfg_u.kernel = kernel;
        cfg_u.replicas = 64;
        cfg_u.sweeps = 64;
        cfg_u.warmup_sweeps = 16;
        cfg_u.interval = 16;
        cfg_u.certify_torus = true;
        cfg_u.certify_attempts = 1;
        cfg_u.warm_start_mwpm = true;
        let cfg_c = cfg_u.clone();

        let opts = BatchRunOptions {
            trials: 1,
            seed: 42,
            cores: 1,
            parallel_mode: ParallelMode::Inside,
            target_cut: None,
            stop_on_target: false,
            emit_spins: true,
        };

        let rep_u = run_solve_batch(g_unit.clone(), vc_u, prof_u, cfg_u, opts.clone()).unwrap();
        let rep_c = run_solve_batch(g_csr.clone(), vc_c, prof_c, cfg_c, opts).unwrap();

        assert_eq!(rep_u.executed_kernel, rep_c.executed_kernel);
        if kernel == KernelKind::MetropolisMsc {
            assert_eq!(rep_u.executed_kernel, "metropolis-msc");
        }
        assert_eq!(rep_u.best_cut, rep_c.best_cut);
        assert_eq!(rep_u.best_ising_energy, rep_c.best_ising_energy);
        assert_eq!(rep_u.mean_cut, rep_c.mean_cut);
        assert_eq!(
            rep_u.trial_records[0].state_fingerprint,
            rep_c.trial_records[0].state_fingerprint
        );
        assert_eq!(
            rep_u.trial_records[0].best_spins,
            rep_c.trial_records[0].best_spins
        );

        let cs_u = rep_u.certification.as_ref().unwrap();
        let cs_c = rep_c.certification.as_ref().unwrap();
        assert!(cs_u.supported_torus);
        assert!(cs_c.supported_torus);
        assert_eq!(cs_u.width, cs_c.width);
        assert_eq!(cs_u.height, cs_c.height);
        assert_eq!(cs_u.odd_faces, cs_c.odd_faces);
        assert_eq!(cs_u.upper_bound, cs_c.upper_bound);
        assert_eq!(cs_u.certified_direct, cs_c.certified_direct);
        assert_eq!(cs_u.certified_optimal, cs_c.certified_optimal);
        assert_eq!(cs_u.winding, cs_c.winding);
        assert_eq!(cs_u.optimality_gap, cs_c.optimality_gap);
    }
}

#[test]
fn csr_negative_cases_reject_torus_window_and_msc_consistently() {
    let g_empty = Graph::from_edges_csr(0, Vec::new()).unwrap();

    let cycle_edges: Vec<(u32, u32, i32)> = (0..12u32)
        .map(|i| {
            let j = (i + 1) % 12;
            let (a, b) = if i < j { (i, j) } else { (j, i) };
            (a, b, if i % 2 == 0 { 1 } else { -1 })
        })
        .collect();
    let g_deg2 = Graph::from_edges_csr(12, cycle_edges).unwrap();

    let mut k6_edges = Vec::new();
    for i in 0..6u32 {
        for j in (i + 1)..6u32 {
            k6_edges.push((i, j, if (i + j) % 2 == 0 { 1 } else { -1 }));
        }
    }
    let g_deg5 = Graph::from_edges_csr(6, k6_edges).unwrap();

    let (_, mut w0_edges) = generate_torus_edges(TorusDim::D2, 4, 7).unwrap();
    w0_edges[0].2 = 0;
    let g_w0 = Graph::from_edges_csr(16, w0_edges).unwrap();

    let (_, mut w2_edges) = generate_torus_edges(TorusDim::D2, 4, 7).unwrap();
    w2_edges[0].2 = 2;
    let g_w2 = Graph::from_edges_csr(16, w2_edges).unwrap();

    for g in [&g_empty, &g_deg2, &g_deg5, &g_w0, &g_w2] {
        assert!(!g.is_unit_weight_4_regular());
        assert!(!g.uses_unit_deg4_storage());
        assert_eq!(detect_signed_torus_dimensions(g), None);
        assert_eq!(RecognizedTopology::recognize(g), RecognizedTopology::None);
        assert!(certify_torus_graph(g, 1, 1, true).unwrap().is_none());
        assert!(TorusWindowGrid::from_graph(g).is_err());
        assert!(MscBipartiteGraph::try_from_graph(g).is_err());

        let vc = VertexColoring::compute(g);
        let prof = GraphProfile::analyze(g, &vc);
        let caps = prof.capabilities(g);
        assert!(!caps.torus_certification_eligible);
        assert!(!caps.packed_msc_eligible);
        assert!(!caps.unit_deg4_fast_path);
    }

    let (n, edges) = generate_torus_edges(TorusDim::D2, 4, 13).unwrap();
    let g_t4 = Graph::from_edges_csr(n, edges).unwrap();
    let prof_t4 = GraphProfile::analyze(&g_t4, &VertexColoring::compute(&g_t4));
    let mismatch = std::panic::catch_unwind(move || {
        let _ = prof_t4.capabilities(&g_deg2);
    });
    assert!(mismatch.is_err());
}
