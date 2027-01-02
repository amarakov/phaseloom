#![cfg(feature = "torus-cert")]
use phaseloom::bit_torus::{write_cert_bundle, BitPackedTorus};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_bundle_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "phaseloom_v040_cert_test_{}_{}",
        std::process::id(),
        tag
    ));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_verifier(bundle_dir: &Path) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_verify_torus_cert");
    Command::new(bin)
        .arg(bundle_dir)
        .output()
        .expect("execute verify_torus_cert")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

#[test]
fn verify_torus_cert_has_zero_solver_imports() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = fs::read_to_string(manifest_dir.join("src/bin/verify_torus_cert.rs"))
        .expect("read verify_torus_cert.rs");
    assert!(!src.contains("warpblossom"));
    assert!(!src.contains("phaseloom::"));
    assert!(!src.contains("use phaseloom"));
}

#[test]
fn end_to_end_cert_bundle_passes_and_rejects_tampering() {
    let mut saw_direct = false;
    let mut saw_kw = false;

    for &side in &[16u32, 32u32, 64u32, 100u32] {
        let mut found = None;
        for seed in 1u64..=32 {
            let torus = BitPackedTorus::generate_pm1(side, side, seed).unwrap();
            let res = torus.certify_kw(6, 2, true).unwrap();
            if res.certified_optimal {
                if side == 16 && !saw_direct && res.certified_direct {
                    saw_direct = true;
                    found = Some((seed, torus, res));
                    break;
                }
                if side == 32 && !saw_kw && !res.certified_direct {
                    saw_kw = true;
                    found = Some((seed, torus, res));
                    break;
                }
                if side > 32 || (saw_direct && saw_kw) {
                    if res.certified_direct {
                        saw_direct = true;
                    } else {
                        saw_kw = true;
                    }
                    found = Some((seed, torus, res));
                    break;
                }
            }
        }
        let (seed, torus, res) = found.expect("found certified optimal torus");
        let dir = temp_bundle_dir(&format!("L{}_s{}", side, seed));
        let manifest = write_cert_bundle(&dir, &torus, seed, &res).unwrap();
        assert!(manifest.certified_optimal);
        assert_eq!(manifest.witness_cut, manifest.upper_bound_u);

        let out = run_verifier(&dir);
        assert!(
            out.status.success(),
            "verifier failed on L={} seed={}: stdout={} stderr={}",
            side,
            seed,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let expected_line = format!(
            "VERIFIED OPTIMAL: Cut(s) == U == {} (gap = 0)",
            res.upper_bound_u
        );
        assert!(
            stdout.contains(&expected_line),
            "unexpected verifier stdout: {}",
            stdout
        );

        if side == 32 {
            let spins_path = dir.join("spins.bin");
            let orig_spins = fs::read(&spins_path).unwrap();
            let mut tampered_spins = orig_spins.clone();
            tampered_spins[0] ^= 1u8;
            fs::write(&spins_path, &tampered_spins).unwrap();
            let out_spin_hash = run_verifier(&dir);
            assert!(!out_spin_hash.status.success());

            let manifest_path = dir.join("manifest.json");
            let orig_manifest_raw = fs::read_to_string(&manifest_path).unwrap();
            let mut mv: Value = serde_json::from_str(&orig_manifest_raw).unwrap();
            mv["sha256"]["spins_bin"] = Value::String(sha256_hex(&tampered_spins));
            fs::write(&manifest_path, serde_json::to_string_pretty(&mv).unwrap()).unwrap();
            let out_spin_cut = run_verifier(&dir);
            assert!(!out_spin_cut.status.success());

            fs::write(&spins_path, &orig_spins).unwrap();
            fs::write(&manifest_path, &orig_manifest_raw).unwrap();

            let dual_path = dir.join("dual_cert.bin");
            let orig_dual = fs::read(&dual_path).unwrap();
            let mut tampered_dual = orig_dual.clone();
            let last_idx = tampered_dual.len() - 1;
            tampered_dual[last_idx] ^= 1u8;
            fs::write(&dual_path, &tampered_dual).unwrap();
            let out_dual_hash = run_verifier(&dir);
            assert!(!out_dual_hash.status.success());

            let mut forged_dual = orig_dual.clone();
            let cur_obj = u64::from_le_bytes(forged_dual[20..28].try_into().unwrap());
            forged_dual[20..28].copy_from_slice(&(cur_obj + 2).to_le_bytes());
            let mut pos = 28usize;
            for _ in 0..torus.num_nodes() {
                if forged_dual[pos] < 126 && forged_dual[pos] > 0 {
                    forged_dual[pos] += 2;
                    break;
                }
                while (forged_dual[pos] & 0x80) != 0 {
                    pos += 1;
                }
                pos += 1;
            }
            fs::write(&dual_path, &forged_dual).unwrap();
            let mut mv2: Value = serde_json::from_str(&orig_manifest_raw).unwrap();
            mv2["sha256"]["dual_cert_bin"] = Value::String(sha256_hex(&forged_dual));
            mv2["matching_cost"] = Value::from(manifest.matching_cost + 1);
            mv2["upper_bound_u"] = Value::from(manifest.upper_bound_u - 1);
            fs::write(&manifest_path, serde_json::to_string_pretty(&mv2).unwrap()).unwrap();
            let out_dual_forged = run_verifier(&dir);
            assert!(!out_dual_forged.status.success());

            fs::write(&dual_path, &orig_dual).unwrap();
            fs::write(&manifest_path, &orig_manifest_raw).unwrap();
            let out_restored = run_verifier(&dir);
            assert!(out_restored.status.success());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    assert!(saw_direct || saw_kw);
}

fn push_varint_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
}

#[test]
fn verify_torus_cert_rejects_dos_payloads() {
    let side = 16u32;
    let mut chosen = None;
    for seed in 1u64..=32 {
        let torus = BitPackedTorus::generate_pm1(side, side, seed).unwrap();
        let res = torus.certify_kw(6, 1, true).unwrap();
        if res.certified_optimal && res.odd_faces > 0 {
            chosen = Some((seed, torus, res));
            break;
        }
    }
    let (seed, torus, res) = chosen.expect("found certified L=16 torus");
    let dir = temp_bundle_dir(&format!("dos_L{}_s{}", side, seed));
    let manifest = write_cert_bundle(&dir, &torus, seed, &res).unwrap();
    let manifest_path = dir.join("manifest.json");
    let dual_path = dir.join("dual_cert.bin");
    let orig_manifest_raw = fs::read_to_string(&manifest_path).unwrap();
    let orig_dual = fs::read(&dual_path).unwrap();
    let n = torus.num_nodes();

    let mut huge_blossoms = Vec::new();
    huge_blossoms.extend_from_slice(b"PLDC0002");
    huge_blossoms.extend_from_slice(&side.to_le_bytes());
    huge_blossoms.extend_from_slice(&side.to_le_bytes());
    huge_blossoms.extend_from_slice(&(manifest.odd_faces as u32).to_le_bytes());
    huge_blossoms.extend_from_slice(&0u64.to_le_bytes());
    huge_blossoms.resize(28 + n, 0u8);
    huge_blossoms.extend_from_slice(&u32::MAX.to_le_bytes());
    fs::write(&dual_path, &huge_blossoms).unwrap();
    let mut mv: Value = serde_json::from_str(&orig_manifest_raw).unwrap();
    mv["sha256"]["dual_cert_bin"] = Value::String(sha256_hex(&huge_blossoms));
    fs::write(&manifest_path, serde_json::to_string_pretty(&mv).unwrap()).unwrap();
    let out1 = run_verifier(&dir);
    assert!(!out1.status.success());
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(err1.contains("blossom count"), "unexpected stderr: {}", err1);

    let mut huge_members = Vec::new();
    huge_members.extend_from_slice(b"PLDC0002");
    huge_members.extend_from_slice(&side.to_le_bytes());
    huge_members.extend_from_slice(&side.to_le_bytes());
    huge_members.extend_from_slice(&(manifest.odd_faces as u32).to_le_bytes());
    huge_members.extend_from_slice(&0u64.to_le_bytes());
    huge_members.resize(28 + n, 0u8);
    huge_members.extend_from_slice(&1u32.to_le_bytes());
    huge_members.extend_from_slice(&u32::MAX.to_le_bytes());
    huge_members.extend_from_slice(&2u32.to_le_bytes());
    huge_members.extend_from_slice(&u32::MAX.to_le_bytes());
    huge_members.extend_from_slice(&[0u8; 12]);
    fs::write(&dual_path, &huge_members).unwrap();
    mv["sha256"]["dual_cert_bin"] = Value::String(sha256_hex(&huge_members));
    fs::write(&manifest_path, serde_json::to_string_pretty(&mv).unwrap()).unwrap();
    let out2 = run_verifier(&dir);
    assert!(!out2.status.success());
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        err2.contains("member count"),
        "unexpected stderr: {}",
        err2
    );

    let first_defect = orig_dual[28..(28 + n)].iter().position(|&b| b != 0);
    let defect_face = first_defect.expect("at least one defect with nonzero y_2x");
    let huge_y = (i32::MAX as u32) - 1;
    let mut huge_moat = Vec::new();
    huge_moat.extend_from_slice(b"PLDC0002");
    huge_moat.extend_from_slice(&side.to_le_bytes());
    huge_moat.extend_from_slice(&side.to_le_bytes());
    huge_moat.extend_from_slice(&(manifest.odd_faces as u32).to_le_bytes());
    huge_moat.extend_from_slice(&u64::from(huge_y).to_le_bytes());
    for i in 0..n {
        if i == defect_face {
            push_varint_u32(&mut huge_moat, huge_y);
        } else {
            huge_moat.push(0u8);
        }
    }
    huge_moat.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&dual_path, &huge_moat).unwrap();
    mv["sha256"]["dual_cert_bin"] = Value::String(sha256_hex(&huge_moat));
    fs::write(&manifest_path, serde_json::to_string_pretty(&mv).unwrap()).unwrap();
    let out3 = run_verifier(&dir);
    assert!(!out3.status.success());
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        err3.contains("moat excess"),
        "unexpected stderr: {}",
        err3
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn verify_torus_cert_rejects_streaming_and_blossom_tampering() {
    let side = 32u32;
    let mut chosen = None;
    for seed in 1u64..=64 {
        let torus = BitPackedTorus::generate_pm1(side, side, seed).unwrap();
        let res = torus.certify_kw(6, 2, true).unwrap();
        if res.certified_optimal && res.odd_faces >= 6 {
            chosen = Some((seed, torus, res));
            break;
        }
    }
    let (seed, torus, res) = chosen.expect("found certified L=32 torus");
    let dir = temp_bundle_dir(&format!("tamper_stream_L{}_s{}", side, seed));
    let manifest = write_cert_bundle(&dir, &torus, seed, &res).unwrap();
    let manifest_path = dir.join("manifest.json");
    let dual_path = dir.join("dual_cert.bin");
    let orig_manifest_raw = fs::read_to_string(&manifest_path).unwrap();
    let orig_dual = fs::read(&dual_path).unwrap();
    let n = torus.num_nodes();

    let run_with_dual = |dual_bytes: &[u8], update_hash: bool| -> std::process::Output {
        fs::write(&dual_path, dual_bytes).unwrap();
        let mut mv: Value = serde_json::from_str(&orig_manifest_raw).unwrap();
        if update_hash {
            mv["sha256"]["dual_cert_bin"] = Value::String(sha256_hex(dual_bytes));
        }
        fs::write(&manifest_path, serde_json::to_string_pretty(&mv).unwrap()).unwrap();
        run_verifier(&dir)
    };

    let mut trailing = orig_dual.clone();
    trailing.push(0u8);
    let out_trailing = run_with_dual(&trailing, true);
    assert!(!out_trailing.status.success());
    assert!(
        String::from_utf8_lossy(&out_trailing.stderr).contains("trailing bytes"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out_trailing.stderr)
    );

    let out_trailing_bad_hash = run_with_dual(&trailing, false);
    assert!(!out_trailing_bad_hash.status.success());

    let truncated = &orig_dual[..orig_dual.len() - 1];
    let out_trunc = run_with_dual(truncated, true);
    assert!(!out_trunc.status.success());

    let mut bad_magic = orig_dual.clone();
    bad_magic[0] = b'X';
    let out_magic = run_with_dual(&bad_magic, true);
    assert!(!out_magic.status.success());
    assert!(String::from_utf8_lossy(&out_magic.stderr).contains("magic"));

    let mut bad_dims = orig_dual.clone();
    bad_dims[8..12].copy_from_slice(&(side + 1).to_le_bytes());
    let out_dims = run_with_dual(&bad_dims, true);
    assert!(!out_dims.status.success());
    assert!(String::from_utf8_lossy(&out_dims.stderr).contains("dimensions"));

    let mut bad_hash_manifest: Value = serde_json::from_str(&orig_manifest_raw).unwrap();
    bad_hash_manifest["sha256"]["dual_cert_bin"] =
        Value::String("0000000000000000000000000000000000000000000000000000000000000000".to_string());
    fs::write(&dual_path, &orig_dual).unwrap();
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&bad_hash_manifest).unwrap(),
    )
    .unwrap();
    let out_bad_hash = run_verifier(&dir);
    assert!(!out_bad_hash.status.success());
    assert!(String::from_utf8_lossy(&out_bad_hash.stderr).contains("SHA-256 mismatch"));

    let word_bit = |words: &[u64], idx: usize| -> bool { ((words[idx >> 6] >> (idx & 63)) & 1) != 0 };
    let mut defect_faces = Vec::new();
    let mut non_defect_face = None;
    let w = side as usize;
    let h = side as usize;
    for y in 0..h {
        let ny = if y + 1 == h { 0 } else { y + 1 };
        for x in 0..w {
            let nx = if x + 1 == w { 0 } else { x + 1 };
            let u = y * w + x;
            let parity = word_bit(torus.j_h(), u)
                ^ word_bit(torus.j_h(), ny * w + x)
                ^ word_bit(torus.j_v(), u)
                ^ word_bit(torus.j_v(), y * w + nx);
            if parity {
                defect_faces.push(u as u32);
            } else if non_defect_face.is_none() {
                non_defect_face = Some(u);
            }
        }
    }
    assert_eq!(defect_faces.len(), manifest.odd_faces);
    let nd = non_defect_face.expect("non-defect face exists");

    let build_custom_dual = |y_vec: &[u32], blossoms: &[(u32, u32, &[u32])]| -> Vec<u8> {
        let mut obj = 0u64;
        for &y in y_vec {
            obj += u64::from(y);
        }
        for &(_, z, _) in blossoms {
            obj += u64::from(z);
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PLDC0002");
        buf.extend_from_slice(&side.to_le_bytes());
        buf.extend_from_slice(&side.to_le_bytes());
        buf.extend_from_slice(&(manifest.odd_faces as u32).to_le_bytes());
        buf.extend_from_slice(&obj.to_le_bytes());
        for &y in y_vec {
            push_varint_u32(&mut buf, y);
        }
        buf.extend_from_slice(&(blossoms.len() as u32).to_le_bytes());
        for &(p, z, ms) in blossoms {
            buf.extend_from_slice(&p.to_le_bytes());
            buf.extend_from_slice(&z.to_le_bytes());
            buf.extend_from_slice(&(ms.len() as u32).to_le_bytes());
            for &m in ms {
                buf.extend_from_slice(&m.to_le_bytes());
            }
        }
        buf
    };

    let mut y_non_defect = vec![0u32; n];
    y_non_defect[nd] = 2;
    let out_nd = run_with_dual(&build_custom_dual(&y_non_defect, &[]), true);
    assert!(!out_nd.status.success());
    assert!(String::from_utf8_lossy(&out_nd.stderr).contains("non-defect dual face"));

    let zeros = vec![0u32; n];
    let even_members = [
        defect_faces[0],
        defect_faces[1],
        defect_faces[2],
        defect_faces[3],
    ];
    let out_even = run_with_dual(
        &build_custom_dual(&zeros, &[(u32::MAX, 2, &even_members)]),
        true,
    );
    assert!(!out_even.status.success());
    assert!(String::from_utf8_lossy(&out_even.stderr).contains("invalid subtree defect count"));

    let odd_members = [defect_faces[0], defect_faces[1], defect_faces[2]];
    let out_zero_z = run_with_dual(
        &build_custom_dual(&zeros, &[(u32::MAX, 0, &odd_members)]),
        true,
    );
    assert!(!out_zero_z.status.success());
    assert!(String::from_utf8_lossy(&out_zero_z.stderr).contains("z_2x"));

    let dup_members = [defect_faces[0], defect_faces[0], defect_faces[1]];
    let out_dup = run_with_dual(
        &build_custom_dual(&zeros, &[(u32::MAX, 2, &dup_members)]),
        true,
    );
    assert!(!out_dup.status.success());
    assert!(String::from_utf8_lossy(&out_dup.stderr).contains("duplicate defect"));

    let other_members = [defect_faces[2], defect_faces[3], defect_faces[4]];
    let out_cycle = run_with_dual(
        &build_custom_dual(&zeros, &[(1, 2, &odd_members), (0, 2, &other_members)]),
        true,
    );
    assert!(!out_cycle.status.success());
    assert!(String::from_utf8_lossy(&out_cycle.stderr).contains("cycle"));

    let out_non_lam = run_with_dual(
        &build_custom_dual(
            &zeros,
            &[(u32::MAX, 2, &odd_members), (u32::MAX, 2, &other_members)],
        ),
        true,
    );
    assert!(!out_non_lam.status.success());
    assert!(String::from_utf8_lossy(&out_non_lam.stderr).contains("duplicate defect"));

    fs::write(&dual_path, &orig_dual).unwrap();
    fs::write(&manifest_path, &orig_manifest_raw).unwrap();
    let out_ok = run_verifier(&dir);
    assert!(out_ok.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn streaming_cert_bundle_verifies_for_zero_and_nonzero_blossom_duals() {
    let mut saw_zero_blossom = false;
    let mut saw_nonzero_blossom = false;

    for &(side, seed) in &[
        (8u32, 1u64),
        (16u32, 1u64),
        (32u32, 5u64),
        (32u32, 7u64),
        (48u32, 3u64),
        (64u32, 11u64),
    ] {
        let torus = BitPackedTorus::generate_pm1(side, side, seed).unwrap();
        let dir_mem = temp_bundle_dir(&format!("cmp_mem_{}_{}", side, seed));
        let dir_stream = temp_bundle_dir(&format!("cmp_stream_{}_{}", side, seed));

        let res_mem = torus.certify_kw(6, 1, true).unwrap();
        let man_mem = write_cert_bundle(&dir_mem, &torus, seed, &res_mem).unwrap();
        let (res_stream, man_stream) = torus
            .certify_kw_streaming_bundle(6, 1, &dir_stream, seed)
            .unwrap();

        assert!(res_stream.dual_cert_bytes.is_none());
        assert_eq!(man_stream.sha256.dual_cert_bin, man_mem.sha256.dual_cert_bin);
        assert_eq!(man_stream.sha256.spins_bin, man_mem.sha256.spins_bin);
        assert_eq!(man_stream.sha256.bonds_jh_jv, man_mem.sha256.bonds_jh_jv);

        let dual_bytes = fs::read(dir_stream.join("dual_cert.bin")).unwrap();
        assert_eq!(dual_bytes, fs::read(dir_mem.join("dual_cert.bin")).unwrap());

        let mut cursor = 28usize;
        let n = (side as usize) * (side as usize);
        for _ in 0..n {
            loop {
                let b = dual_bytes[cursor];
                cursor += 1;
                if (b & 0x80) == 0 {
                    break;
                }
            }
        }
        let n_blossoms = u32::from_le_bytes(dual_bytes[cursor..cursor + 4].try_into().unwrap());
        if n_blossoms == 0 {
            saw_zero_blossom = true;
        } else {
            saw_nonzero_blossom = true;
        }

        if res_stream.certified_optimal {
            let out = run_verifier(&dir_stream);
            assert!(
                out.status.success(),
                "verifier failed on streamed bundle L={} seed={} n_blossoms={}: stderr={}",
                side,
                seed,
                n_blossoms,
                String::from_utf8_lossy(&out.stderr)
            );
        }

        let _ = fs::remove_dir_all(&dir_mem);
        let _ = fs::remove_dir_all(&dir_stream);
    }
    assert!(saw_zero_blossom);
    assert!(saw_nonzero_blossom);
}
