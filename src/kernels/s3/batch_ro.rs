use super::align::{
    encode_plane_entry, eval_fused_edges_u16, eval_fused_edges_u64, jacobi_eigen_4x4,
    normalize_plane_eval_normal, prepare_householder_op, HouseholderOp,
    S3AlignScratch, S3AlignSelection,
};
use super::layout::random_unit_4d;
use super::state_f32::S3StateF32;
use super::state_f64::S3State;
use crate::exchange::RgcxReplica;
use crate::graph::Graph;
use crate::kernels::simd::{VecF32, VecF64};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

struct BatchBitsTask<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
}

struct BatchV1U16Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
    packed: [&'a mut [u16]; 8],
}

struct BatchV1U64Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 8],
    cand: [&'a mut [u64]; 8],
}

struct BatchU16Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u16]; 8],
}

struct BatchU8Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u8]; 8],
}

struct BatchU64Task<'a, V: VecF32> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u64]; 8],
}

pub(crate) fn align_and_binarize_s3_f32_batch_ro<V: VecF32>(
    graph: &Graph,
    state: &S3StateF32<V>,
    rep_chunk: &mut [RgcxReplica<()>],
    seeds: &[u64],
    num_random_cuts: usize,
    scratches: &mut [S3AlignScratch],
    parallel: bool,
) {
    const CHUNK_WORDS: usize = 64;
    const CHUNK_NODES: usize = CHUNK_WORDS * 64;

    let count = rep_chunk.len();
    assert!(count > 0 && count <= V::LANES && count <= 8);
    assert_eq!(seeds.len(), count);
    assert!(scratches.len() >= count);

    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(state.phases.len(), n);
    for rep in rep_chunk.iter() {
        assert!(rep.bits().len() >= num_words);
    }

    if graph.has_fields() {
        let num_chunks = n.div_ceil(CHUNK_NODES);
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in bits_iters.iter_mut().enumerate() {
                b_arr[l] = iter.next().expect("bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_fields = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    let s0 = a0.as_ref();
                    for (l, word) in words.iter_mut().take(count).enumerate() {
                        *word |= u64::from(s0[l] >= 0.0_f32) << bit_pos;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(words.iter()) {
                    dst_bits[w] = word;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_fields);
        } else {
            for task in &mut tasks {
                run_fields(task);
            }
        }
        let eval_lane = |rep: &mut RgcxReplica<()>| {
            let (bits, cut) = rep.bits_cut_mut();
            if bits.len() > num_words {
                bits[num_words..].fill(0);
            }
            *cut = graph.calculate_cut_bits(bits);
            rep.clear_lazy_flip();
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().for_each(eval_lane);
        } else {
            for rep in rep_chunk.iter_mut() {
                eval_lane(rep);
            }
        }
        return;
    }

    for (sc, &seed) in scratches.iter_mut().take(count).zip(seeds.iter()) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        sc.rand_normals.clear();
        sc.rand_normals.reserve(num_random_cuts);
        for _ in 0..num_random_cuts {
            sc.rand_normals.push(random_unit_4d(&mut rng));
        }
    }

    let num_chunks = n.div_ceil(CHUNK_NODES);
    let mut total_cov = [[0.0_f64; 10]; 8];
    let k_fast = if num_random_cuts <= 7 {
        let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.plane_cand_u16.len() < n {
                sc.plane_cand_u16.resize(n, 0);
            }
            rand_refs[l] = sc.rand_normals.as_slice();
            packed_iters.push(sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchV1U16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            let mut u_arr: [&mut [u16]; 8] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(BatchV1U16Task {
                phases: p_chunk,
                bits: b_arr,
                packed: u_arr,
            });
        }
        let run_v1 = |task: &mut BatchV1U16Task<'_, V>| -> [[f64; 10]; 8] {
            let mut cov10 = [[0.0_f64; 10]; 8];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 8];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u8::from(v0 >= 0.0);
                        e0_words[l] |= u64::from(b0) << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u8 << (k + 1);
                            }
                        }
                        task.packed[l][local_i] = u16::from(mask);
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 8]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for l in 0..count {
                    for c in 0..10 {
                        total_cov[l][c] += part[l][c];
                    }
                }
            }
        }
        num_random_cuts
    } else {
        let k_fast = num_random_cuts.min(63);
        let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
        let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.cand_u64.len() < n {
                sc.cand_u64.resize(n, 0);
            }
            if sc.k_flip.len() < n {
                sc.k_flip.resize(n, 0);
            }
            rand_refs[l] = &sc.rand_normals[..k_fast];
            cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchV1U64Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            let mut c_arr: [&mut [u64]; 8] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                c_arr[l] = cand_iters[l].next().expect("cand chunk");
            }
            tasks.push(BatchV1U64Task {
                phases: p_chunk,
                bits: b_arr,
                cand: c_arr,
            });
        }
        let run_v1 = |task: &mut BatchV1U64Task<'_, V>| -> [[f64; 10]; 8] {
            let mut cov10 = [[0.0_f64; 10]; 8];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 8];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u64::from(v0 >= 0.0);
                        e0_words[l] |= b0 << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << (k + 1);
                            }
                        }
                        task.cand[l][local_i] = mask;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 8]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for l in 0..count {
                    for c in 0..10 {
                        total_cov[l][c] += part[l][c];
                    }
                }
            }
        }
        k_fast
    };

    for rep in rep_chunk.iter_mut() {
        if rep.bits().len() > num_words {
            rep.bits_mut()[num_words..].fill(0);
        }
    }

    let mut v1s = [[0.0_f64; 4]; 8];
    let mut v2s = [[0.0_f64; 4]; 8];
    for l in 0..count {
        let cv = total_cov[l];
        let cov = [
            [cv[0], cv[1], cv[2], cv[3]],
            [cv[1], cv[4], cv[5], cv[6]],
            [cv[2], cv[5], cv[7], cv[8]],
            [cv[3], cv[6], cv[8], cv[9]],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        v1s[l] = evecs[0];
        v2s[l] = evecs[1];
    }

    if num_random_cuts <= 7 {
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<BatchU16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut u_arr: [&mut [u16]; 8] = Default::default();
            for l in 0..count {
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(BatchU16Task {
                phases: p_chunk,
                out: u_arr,
            });
        }
        let run_v2 = |task: &mut BatchU16Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for l in 0..count {
                    let p = [
                        f64::from(s0[l]),
                        f64::from(s1[l]),
                        f64::from(s2[l]),
                        f64::from(s3[l]),
                    ];
                    let entry = encode_plane_entry(p, v1s[l], v2s[l]);
                    task.out[l][local_i] |= u16::from(entry) << 8;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    } else {
        let mut kflip_iters: Vec<std::slice::ChunksMut<'_, u8>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.k_flip[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<BatchU8Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut k_arr: [&mut [u8]; 8] = Default::default();
            for l in 0..count {
                k_arr[l] = kflip_iters[l].next().expect("kflip chunk");
            }
            tasks.push(BatchU8Task {
                phases: p_chunk,
                out: k_arr,
            });
        }
        let run_v2 = |task: &mut BatchU8Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for l in 0..count {
                    let p = [
                        f64::from(s0[l]),
                        f64::from(s1[l]),
                        f64::from(s2[l]),
                        f64::from(s3[l]),
                    ];
                    task.out[l][local_i] = encode_plane_entry(p, v1s[l], v2s[l]);
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    }

    let eval_e1 = |(l, sc): (usize, &S3AlignScratch)| -> ([i64; 64], Option<[f64; 4]>) {
        let (cand_cuts, plane_normal) = if num_random_cuts <= 7 {
            eval_fused_edges_u16(graph, &sc.plane_cand_u16[..n], v1s[l], v2s[l])
        } else {
            eval_fused_edges_u64(graph, &sc.cand_u64[..n], &sc.k_flip[..n], v1s[l], v2s[l])
        };
        (cand_cuts, normalize_plane_eval_normal(plane_normal))
    };
    let e1_results: Vec<([i64; 64], Option<[f64; 4]>)> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e1)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e1).collect()
    };

    let mut eval_ns: [Option<[f64; 4]>; 8] = [None; 8];
    let mut any_plane = false;
    for (l, &(_, en)) in e1_results.iter().enumerate() {
        eval_ns[l] = en;
        if en.is_some() {
            any_plane = true;
        }
    }

    if any_plane {
        let mut tmp_iters: Vec<std::slice::ChunksMut<'_, u64>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| {
                if sc.tmp_bits.len() < num_words {
                    sc.tmp_bits.resize(num_words, 0);
                }
                sc.tmp_bits[..num_words].chunks_mut(CHUNK_WORDS)
            })
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut t_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in tmp_iters.iter_mut().enumerate() {
                t_arr[l] = iter.next().expect("tmp_bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: t_arr,
            });
        }
        let run_v3 = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                        if let Some(en) = en_opt {
                            let dot = f64::from(s0[l]) * en[0]
                                + f64::from(s1[l]) * en[1]
                                + f64::from(s2[l]) * en[2]
                                + f64::from(s3[l]) * en[3];
                            if dot >= 0.0 {
                                words[l] |= 1u64 << bit_pos;
                            }
                        }
                    }
                }
                for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                    if en_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v3);
        } else {
            for task in &mut tasks {
                run_v3(task);
            }
        }
    }

    let eval_e2 = |(l, sc): (usize, &S3AlignScratch)| -> S3AlignSelection {
        let (cand_cuts, eval_n_opt) = e1_results[l];
        let e0_cut = cand_cuts[0];
        let mut best_cut = e0_cut;
        let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
        let mut need_householder = false;

        if let Some(eval_n) = eval_n_opt {
            let exact_plane_cut = graph.calculate_cut_bits(&sc.tmp_bits[..num_words]);
            if exact_plane_cut > best_cut {
                best_cut = exact_plane_cut;
                best_normal = eval_n;
                need_householder = true;
            }
        }

        for (k, &nr) in sc.rand_normals[..k_fast].iter().enumerate() {
            let c = cand_cuts[k + 1];
            if c > best_cut {
                best_cut = c;
                best_normal = nr;
                need_householder = true;
            }
        }

        S3AlignSelection {
            e0_cut,
            best_cut,
            best_normal,
            need_householder,
        }
    };
    let mut selections: Vec<S3AlignSelection> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e2)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e2).collect()
    };

    if num_random_cuts > k_fast {
        let mut offset = k_fast;
        while offset < num_random_cuts {
            let chunk_len = (num_random_cuts - offset).min(64);
            let mut rand_refs: [&[[f64; 4]]; 8] = [&[]; 8];
            let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
            for (l, sc) in scratches.iter_mut().take(count).enumerate() {
                rand_refs[l] = &sc.rand_normals[offset..offset + chunk_len];
                cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
            }
            let mut tasks: Vec<BatchU64Task<'_, V>> = Vec::with_capacity(num_chunks);
            for p_chunk in state.phases.chunks(CHUNK_NODES) {
                let mut c_arr: [&mut [u64]; 8] = Default::default();
                for l in 0..count {
                    c_arr[l] = cand_iters[l].next().expect("tail cand chunk");
                }
                tasks.push(BatchU64Task {
                    phases: p_chunk,
                    out: c_arr,
                });
            }
            let run_tail = |task: &mut BatchU64Task<'_, V>| {
                for (local_i, node) in task.phases.iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for l in 0..count {
                        let v0 = f64::from(s0[l]);
                        let v1 = f64::from(s1[l]);
                        let v2 = f64::from(s2[l]);
                        let v3 = f64::from(s3[l]);
                        let mut mask = 0u64;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << k;
                            }
                        }
                        task.out[l][local_i] = mask;
                    }
                }
            };
            if parallel && tasks.len() > 1 {
                tasks.par_iter_mut().for_each(run_tail);
            } else {
                for task in &mut tasks {
                    run_tail(task);
                }
            }

            let eval_tail = |(sc, sel): (&S3AlignScratch, &mut S3AlignSelection)| {
                let mut chunk_cuts = [0i64; 64];
                let cand_slice = &sc.cand_u64[..n];
                for &(u, v, w) in graph.edges() {
                    let mut rem = cand_slice[u as usize] ^ cand_slice[v as usize];
                    if rem == 0 {
                        continue;
                    }
                    let w64 = i64::from(w);
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        chunk_cuts[tz] += w64;
                    }
                }
                for (k, &nr) in sc.rand_normals[offset..offset + chunk_len]
                    .iter()
                    .enumerate()
                {
                    let c = chunk_cuts[k];
                    if c > sel.best_cut {
                        sel.best_cut = c;
                        sel.best_normal = nr;
                        sel.need_householder = true;
                    }
                }
            };
            if parallel && count > 1 {
                scratches[..count]
                    .par_iter()
                    .zip(selections.par_iter_mut())
                    .for_each(eval_tail);
            } else {
                for pair in scratches[..count].iter().zip(selections.iter_mut()) {
                    eval_tail(pair);
                }
            }
            offset += chunk_len;
        }
    }

    let mut ops: [Option<HouseholderOp>; 8] = [None; 8];
    let mut any_rebinarize = false;
    for (l, (rep, sel)) in rep_chunk.iter_mut().zip(selections.iter()).enumerate() {
        if sel.need_householder {
            match prepare_householder_op(sel.best_normal) {
                HouseholderOp::Identity => {
                    *rep.bits_cut_mut().1 = sel.e0_cut;
                }
                op => {
                    ops[l] = Some(op);
                    any_rebinarize = true;
                }
            }
        } else {
            *rep.bits_cut_mut().1 = sel.best_cut;
        }
    }

    if any_rebinarize {
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 8] = Default::default();
            for (l, iter) in bits_iters.iter_mut().enumerate() {
                b_arr[l] = iter.next().expect("bits chunk");
            }
            tasks.push(BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_v4 = |task: &mut BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 8];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, op_opt) in ops.iter().take(count).enumerate() {
                        match op_opt {
                            Some(HouseholderOp::Negate) => {
                                if -f64::from(s0[l]) >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            Some(HouseholderOp::Reflect { w: hw, inv_half_w2 }) => {
                                let v0 = f64::from(s0[l]);
                                let v1 = f64::from(s1[l]);
                                let v2 = f64::from(s2[l]);
                                let v3 = f64::from(s3[l]);
                                let dot =
                                    hw[0] * v0 + hw[1] * v1 + hw[2] * v2 + hw[3] * v3;
                                let r0 = v0 - (dot * inv_half_w2) * hw[0];
                                if r0 >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for (l, op_opt) in ops.iter().take(count).enumerate() {
                    if op_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v4);
        } else {
            for task in &mut tasks {
                run_v4(task);
            }
        }

        let eval_e3 = |(l, rep): (usize, &mut RgcxReplica<()>)| {
            if ops[l].is_some() {
                let (bits, cut) = rep.bits_cut_mut();
                *cut = graph.calculate_cut_bits(bits);
            }
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().enumerate().for_each(eval_e3);
        } else {
            for pair in rep_chunk.iter_mut().enumerate() {
                eval_e3(pair);
            }
        }
    }

    for rep in rep_chunk.iter_mut() {
        rep.clear_lazy_flip();
    }
}

struct F64BatchBitsTask<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
}

struct F64BatchV1U16Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
    packed: [&'a mut [u16]; 4],
}

struct F64BatchV1U64Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    bits: [&'a mut [u64]; 4],
    cand: [&'a mut [u64]; 4],
}

struct F64BatchU16Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u16]; 4],
}

struct F64BatchU8Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u8]; 4],
}

struct F64BatchU64Task<'a, V: VecF64> {
    phases: &'a [[V; 4]],
    out: [&'a mut [u64]; 4],
}

pub(crate) fn align_and_binarize_s3_f64_batch_ro<V: VecF64>(
    graph: &Graph,
    state: &S3State<V>,
    rep_chunk: &mut [RgcxReplica<()>],
    seeds: &[u64],
    num_random_cuts: usize,
    scratches: &mut [S3AlignScratch],
    parallel: bool,
) {
    const CHUNK_WORDS: usize = 64;
    const CHUNK_NODES: usize = CHUNK_WORDS * 64;

    let count = rep_chunk.len();
    assert!(count > 0 && count <= V::LANES && count <= 4);
    assert_eq!(seeds.len(), count);
    assert!(scratches.len() >= count);

    let n = graph.num_nodes();
    let num_words = graph.num_words();
    assert_eq!(state.phases.len(), n);
    for rep in rep_chunk.iter() {
        assert!(rep.bits().len() >= num_words);
    }

    if graph.has_fields() {
        let num_chunks = n.div_ceil(CHUNK_NODES);
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in b_arr.iter_mut().take(count).zip(bits_iters.iter_mut()) {
                *dst_slot = iter.next().expect("bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_fields = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    let s0 = a0.as_ref();
                    for (l, word) in words.iter_mut().take(count).enumerate() {
                        *word |= u64::from(s0[l] >= 0.0) << bit_pos;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(words.iter()) {
                    dst_bits[w] = word;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_fields);
        } else {
            for task in &mut tasks {
                run_fields(task);
            }
        }
        let eval_lane = |rep: &mut RgcxReplica<()>| {
            let (bits, cut) = rep.bits_cut_mut();
            if bits.len() > num_words {
                bits[num_words..].fill(0);
            }
            *cut = graph.calculate_cut_bits(bits);
            rep.clear_lazy_flip();
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().for_each(eval_lane);
        } else {
            for rep in rep_chunk.iter_mut() {
                eval_lane(rep);
            }
        }
        return;
    }

    for (sc, &seed) in scratches.iter_mut().take(count).zip(seeds.iter()) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        sc.rand_normals.clear();
        sc.rand_normals.reserve(num_random_cuts);
        for _ in 0..num_random_cuts {
            sc.rand_normals.push(random_unit_4d(&mut rng));
        }
    }

    let num_chunks = n.div_ceil(CHUNK_NODES);
    let mut total_cov = [[0.0_f64; 10]; 4];
    let k_fast = if num_random_cuts <= 7 {
        let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.plane_cand_u16.len() < n {
                sc.plane_cand_u16.resize(n, 0);
            }
            rand_refs[l] = sc.rand_normals.as_slice();
            packed_iters.push(sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchV1U16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            let mut u_arr: [&mut [u16]; 4] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                u_arr[l] = packed_iters[l].next().expect("packed chunk");
            }
            tasks.push(F64BatchV1U16Task {
                phases: p_chunk,
                bits: b_arr,
                packed: u_arr,
            });
        }
        let run_v1 = |task: &mut F64BatchV1U16Task<'_, V>| -> [[f64; 10]; 4] {
            let mut cov10 = [[0.0_f64; 10]; 4];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 4];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u8::from(v0 >= 0.0);
                        e0_words[l] |= u64::from(b0) << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u8 << (k + 1);
                            }
                        }
                        task.packed[l][local_i] = u16::from(mask);
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 4]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for (dst_cv, src_cv) in total_cov.iter_mut().take(count).zip(part.iter()) {
                    for (d, &s) in dst_cv.iter_mut().zip(src_cv.iter()) {
                        *d += s;
                    }
                }
            }
        }
        num_random_cuts
    } else {
        let k_fast = num_random_cuts.min(63);
        let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
        let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
        for (l, sc) in scratches.iter_mut().take(count).enumerate() {
            if sc.cand_u64.len() < n {
                sc.cand_u64.resize(n, 0);
            }
            if sc.k_flip.len() < n {
                sc.k_flip.resize(n, 0);
            }
            rand_refs[l] = &sc.rand_normals[..k_fast];
            cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
        }
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchV1U64Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            let mut c_arr: [&mut [u64]; 4] = Default::default();
            for l in 0..count {
                b_arr[l] = bits_iters[l].next().expect("bits chunk");
                c_arr[l] = cand_iters[l].next().expect("cand chunk");
            }
            tasks.push(F64BatchV1U64Task {
                phases: p_chunk,
                bits: b_arr,
                cand: c_arr,
            });
        }
        let run_v1 = |task: &mut F64BatchV1U64Task<'_, V>| -> [[f64; 10]; 4] {
            let mut cov10 = [[0.0_f64; 10]; 4];
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut e0_words = [0u64; 4];
                for local_i in base..end {
                    let node = &task.phases[local_i];
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    let bit_pos = local_i - base;
                    for l in 0..count {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let cv = &mut cov10[l];
                        cv[0] += v0 * v0;
                        cv[1] += v0 * v1;
                        cv[2] += v0 * v2;
                        cv[3] += v0 * v3;
                        cv[4] += v1 * v1;
                        cv[5] += v1 * v2;
                        cv[6] += v1 * v3;
                        cv[7] += v2 * v2;
                        cv[8] += v2 * v3;
                        cv[9] += v3 * v3;

                        let b0 = u64::from(v0 >= 0.0);
                        e0_words[l] |= b0 << bit_pos;
                        let mut mask = b0;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << (k + 1);
                            }
                        }
                        task.cand[l][local_i] = mask;
                    }
                }
                for (dst_bits, &word) in task.bits.iter_mut().take(count).zip(e0_words.iter()) {
                    dst_bits[w] = word;
                }
            }
            cov10
        };
        let parts: Vec<[[f64; 10]; 4]> = if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().map(run_v1).collect()
        } else {
            tasks.iter_mut().map(run_v1).collect()
        };
        if let Some((first, rest)) = parts.split_first() {
            total_cov = *first;
            for part in rest {
                for (dst_cv, src_cv) in total_cov.iter_mut().take(count).zip(part.iter()) {
                    for (d, &s) in dst_cv.iter_mut().zip(src_cv.iter()) {
                        *d += s;
                    }
                }
            }
        }
        k_fast
    };

    for rep in rep_chunk.iter_mut() {
        if rep.bits().len() > num_words {
            rep.bits_mut()[num_words..].fill(0);
        }
    }

    let mut v1s = [[0.0_f64; 4]; 4];
    let mut v2s = [[0.0_f64; 4]; 4];
    for l in 0..count {
        let cv = total_cov[l];
        let cov = [
            [cv[0], cv[1], cv[2], cv[3]],
            [cv[1], cv[4], cv[5], cv[6]],
            [cv[2], cv[5], cv[7], cv[8]],
            [cv[3], cv[6], cv[8], cv[9]],
        ];
        let (_evals, evecs) = jacobi_eigen_4x4(cov);
        v1s[l] = evecs[0];
        v2s[l] = evecs[1];
    }

    if num_random_cuts <= 7 {
        let mut packed_iters: Vec<std::slice::ChunksMut<'_, u16>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.plane_cand_u16[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<F64BatchU16Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut u_arr: [&mut [u16]; 4] = Default::default();
            for (dst_slot, iter) in u_arr.iter_mut().take(count).zip(packed_iters.iter_mut()) {
                *dst_slot = iter.next().expect("packed chunk");
            }
            tasks.push(F64BatchU16Task {
                phases: p_chunk,
                out: u_arr,
            });
        }
        let run_v2 = |task: &mut F64BatchU16Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                    let p = [s0[l], s1[l], s2[l], s3[l]];
                    let entry = encode_plane_entry(p, v1s[l], v2s[l]);
                    out_slice[local_i] |= u16::from(entry) << 8;
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    } else {
        let mut kflip_iters: Vec<std::slice::ChunksMut<'_, u8>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| sc.k_flip[..n].chunks_mut(CHUNK_NODES))
            .collect();
        let mut tasks: Vec<F64BatchU8Task<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut k_arr: [&mut [u8]; 4] = Default::default();
            for (dst_slot, iter) in k_arr.iter_mut().take(count).zip(kflip_iters.iter_mut()) {
                *dst_slot = iter.next().expect("kflip chunk");
            }
            tasks.push(F64BatchU8Task {
                phases: p_chunk,
                out: k_arr,
            });
        }
        let run_v2 = |task: &mut F64BatchU8Task<'_, V>| {
            for (local_i, node) in task.phases.iter().enumerate() {
                let mut a0 = V::LaneArray::default();
                let mut a1 = V::LaneArray::default();
                let mut a2 = V::LaneArray::default();
                let mut a3 = V::LaneArray::default();
                node[0].store_array(&mut a0);
                node[1].store_array(&mut a1);
                node[2].store_array(&mut a2);
                node[3].store_array(&mut a3);
                let s0 = a0.as_ref();
                let s1 = a1.as_ref();
                let s2 = a2.as_ref();
                let s3 = a3.as_ref();
                for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                    let p = [s0[l], s1[l], s2[l], s3[l]];
                    out_slice[local_i] = encode_plane_entry(p, v1s[l], v2s[l]);
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v2);
        } else {
            for task in &mut tasks {
                run_v2(task);
            }
        }
    }

    let eval_e1 = |(l, sc): (usize, &S3AlignScratch)| -> ([i64; 64], Option<[f64; 4]>) {
        let (cand_cuts, plane_normal) = if num_random_cuts <= 7 {
            eval_fused_edges_u16(graph, &sc.plane_cand_u16[..n], v1s[l], v2s[l])
        } else {
            eval_fused_edges_u64(graph, &sc.cand_u64[..n], &sc.k_flip[..n], v1s[l], v2s[l])
        };
        (cand_cuts, normalize_plane_eval_normal(plane_normal))
    };
    let e1_results: Vec<([i64; 64], Option<[f64; 4]>)> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e1)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e1).collect()
    };

    let mut eval_ns: [Option<[f64; 4]>; 4] = [None; 4];
    let mut any_plane = false;
    for (l, &(_, en)) in e1_results.iter().enumerate() {
        eval_ns[l] = en;
        if en.is_some() {
            any_plane = true;
        }
    }

    if any_plane {
        let mut tmp_iters: Vec<std::slice::ChunksMut<'_, u64>> = scratches
            .iter_mut()
            .take(count)
            .map(|sc| {
                if sc.tmp_bits.len() < num_words {
                    sc.tmp_bits.resize(num_words, 0);
                }
                sc.tmp_bits[..num_words].chunks_mut(CHUNK_WORDS)
            })
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut t_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in t_arr.iter_mut().take(count).zip(tmp_iters.iter_mut()) {
                *dst_slot = iter.next().expect("tmp_bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: t_arr,
            });
        }
        let run_v3 = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                        if let Some(en) = en_opt {
                            let dot = s0[l] * en[0] + s1[l] * en[1] + s2[l] * en[2] + s3[l] * en[3];
                            if dot >= 0.0 {
                                words[l] |= 1u64 << bit_pos;
                            }
                        }
                    }
                }
                for (l, en_opt) in eval_ns.iter().take(count).enumerate() {
                    if en_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v3);
        } else {
            for task in &mut tasks {
                run_v3(task);
            }
        }
    }

    let eval_e2 = |(l, sc): (usize, &S3AlignScratch)| -> S3AlignSelection {
        let (cand_cuts, eval_n_opt) = e1_results[l];
        let e0_cut = cand_cuts[0];
        let mut best_cut = e0_cut;
        let mut best_normal = [1.0_f64, 0.0, 0.0, 0.0];
        let mut need_householder = false;

        if let Some(eval_n) = eval_n_opt {
            let exact_plane_cut = graph.calculate_cut_bits(&sc.tmp_bits[..num_words]);
            if exact_plane_cut > best_cut {
                best_cut = exact_plane_cut;
                best_normal = eval_n;
                need_householder = true;
            }
        }

        for (k, &nr) in sc.rand_normals[..k_fast].iter().enumerate() {
            let c = cand_cuts[k + 1];
            if c > best_cut {
                best_cut = c;
                best_normal = nr;
                need_householder = true;
            }
        }

        S3AlignSelection {
            e0_cut,
            best_cut,
            best_normal,
            need_householder,
        }
    };
    let mut selections: Vec<S3AlignSelection> = if parallel && count > 1 {
        scratches[..count]
            .par_iter()
            .enumerate()
            .map(eval_e2)
            .collect()
    } else {
        scratches[..count].iter().enumerate().map(eval_e2).collect()
    };

    if num_random_cuts > k_fast {
        let mut offset = k_fast;
        while offset < num_random_cuts {
            let chunk_len = (num_random_cuts - offset).min(64);
            let mut rand_refs: [&[[f64; 4]]; 4] = [&[]; 4];
            let mut cand_iters: Vec<std::slice::ChunksMut<'_, u64>> = Vec::with_capacity(count);
            for (l, sc) in scratches.iter_mut().take(count).enumerate() {
                rand_refs[l] = &sc.rand_normals[offset..offset + chunk_len];
                cand_iters.push(sc.cand_u64[..n].chunks_mut(CHUNK_NODES));
            }
            let mut tasks: Vec<F64BatchU64Task<'_, V>> = Vec::with_capacity(num_chunks);
            for p_chunk in state.phases.chunks(CHUNK_NODES) {
                let mut c_arr: [&mut [u64]; 4] = Default::default();
                for (dst_slot, iter) in c_arr.iter_mut().take(count).zip(cand_iters.iter_mut()) {
                    *dst_slot = iter.next().expect("tail cand chunk");
                }
                tasks.push(F64BatchU64Task {
                    phases: p_chunk,
                    out: c_arr,
                });
            }
            let run_tail = |task: &mut F64BatchU64Task<'_, V>| {
                for (local_i, node) in task.phases.iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, out_slice) in task.out.iter_mut().take(count).enumerate() {
                        let v0 = s0[l];
                        let v1 = s1[l];
                        let v2 = s2[l];
                        let v3 = s3[l];
                        let mut mask = 0u64;
                        for (k, nr) in rand_refs[l].iter().enumerate() {
                            let dot = v0 * nr[0] + v1 * nr[1] + v2 * nr[2] + v3 * nr[3];
                            if dot >= 0.0 {
                                mask |= 1u64 << k;
                            }
                        }
                        out_slice[local_i] = mask;
                    }
                }
            };
            if parallel && tasks.len() > 1 {
                tasks.par_iter_mut().for_each(run_tail);
            } else {
                for task in &mut tasks {
                    run_tail(task);
                }
            }

            let eval_tail = |(sc, sel): (&S3AlignScratch, &mut S3AlignSelection)| {
                let mut chunk_cuts = [0i64; 64];
                let cand_slice = &sc.cand_u64[..n];
                for &(u, v, w) in graph.edges() {
                    let mut rem = cand_slice[u as usize] ^ cand_slice[v as usize];
                    if rem == 0 {
                        continue;
                    }
                    let w64 = i64::from(w);
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        chunk_cuts[tz] += w64;
                    }
                }
                for (k, &nr) in sc.rand_normals[offset..offset + chunk_len]
                    .iter()
                    .enumerate()
                {
                    let c = chunk_cuts[k];
                    if c > sel.best_cut {
                        sel.best_cut = c;
                        sel.best_normal = nr;
                        sel.need_householder = true;
                    }
                }
            };
            if parallel && count > 1 {
                scratches[..count]
                    .par_iter()
                    .zip(selections.par_iter_mut())
                    .for_each(eval_tail);
            } else {
                for pair in scratches[..count].iter().zip(selections.iter_mut()) {
                    eval_tail(pair);
                }
            }
            offset += chunk_len;
        }
    }

    let mut ops: [Option<HouseholderOp>; 4] = [None; 4];
    let mut any_rebinarize = false;
    for (l, (rep, sel)) in rep_chunk.iter_mut().zip(selections.iter()).enumerate() {
        if sel.need_householder {
            match prepare_householder_op(sel.best_normal) {
                HouseholderOp::Identity => {
                    *rep.bits_cut_mut().1 = sel.e0_cut;
                }
                op => {
                    ops[l] = Some(op);
                    any_rebinarize = true;
                }
            }
        } else {
            *rep.bits_cut_mut().1 = sel.best_cut;
        }
    }

    if any_rebinarize {
        let mut bits_iters: Vec<std::slice::ChunksMut<'_, u64>> = rep_chunk
            .iter_mut()
            .map(|rep| rep.bits_mut()[..num_words].chunks_mut(CHUNK_WORDS))
            .collect();
        let mut tasks: Vec<F64BatchBitsTask<'_, V>> = Vec::with_capacity(num_chunks);
        for p_chunk in state.phases.chunks(CHUNK_NODES) {
            let mut b_arr: [&mut [u64]; 4] = Default::default();
            for (dst_slot, iter) in b_arr.iter_mut().take(count).zip(bits_iters.iter_mut()) {
                *dst_slot = iter.next().expect("bits chunk");
            }
            tasks.push(F64BatchBitsTask {
                phases: p_chunk,
                bits: b_arr,
            });
        }
        let run_v4 = |task: &mut F64BatchBitsTask<'_, V>| {
            let chunk_nodes = task.phases.len();
            let chunk_words = task.bits[0].len();
            for w in 0..chunk_words {
                let base = w << 6;
                let end = (base + 64).min(chunk_nodes);
                let mut words = [0u64; 4];
                for (bit_pos, node) in task.phases[base..end].iter().enumerate() {
                    let mut a0 = V::LaneArray::default();
                    let mut a1 = V::LaneArray::default();
                    let mut a2 = V::LaneArray::default();
                    let mut a3 = V::LaneArray::default();
                    node[0].store_array(&mut a0);
                    node[1].store_array(&mut a1);
                    node[2].store_array(&mut a2);
                    node[3].store_array(&mut a3);
                    let s0 = a0.as_ref();
                    let s1 = a1.as_ref();
                    let s2 = a2.as_ref();
                    let s3 = a3.as_ref();
                    for (l, op_opt) in ops.iter().take(count).enumerate() {
                        match op_opt {
                            Some(HouseholderOp::Negate) => {
                                if -s0[l] >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            Some(HouseholderOp::Reflect { w: hw, inv_half_w2 }) => {
                                let v0 = s0[l];
                                let v1 = s1[l];
                                let v2 = s2[l];
                                let v3 = s3[l];
                                let dot = hw[0] * v0 + hw[1] * v1 + hw[2] * v2 + hw[3] * v3;
                                let r0 = v0 - (dot * inv_half_w2) * hw[0];
                                if r0 >= 0.0 {
                                    words[l] |= 1u64 << bit_pos;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for (l, op_opt) in ops.iter().take(count).enumerate() {
                    if op_opt.is_some() {
                        task.bits[l][w] = words[l];
                    }
                }
            }
        };
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().for_each(run_v4);
        } else {
            for task in &mut tasks {
                run_v4(task);
            }
        }

        let eval_e3 = |(l, rep): (usize, &mut RgcxReplica<()>)| {
            if ops[l].is_some() {
                let (bits, cut) = rep.bits_cut_mut();
                *cut = graph.calculate_cut_bits(bits);
            }
        };
        if parallel && count > 1 {
            rep_chunk.par_iter_mut().enumerate().for_each(eval_e3);
        } else {
            for pair in rep_chunk.iter_mut().enumerate() {
                eval_e3(pair);
            }
        }
    }

    for rep in rep_chunk.iter_mut() {
        rep.clear_lazy_flip();
    }
}

