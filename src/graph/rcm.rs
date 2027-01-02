pub fn permute_bits_old_to_new(
    old_bits: &[u64],
    new_to_old: &[u32],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(old_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u_u32) in new_to_old.iter().enumerate() {
        let old_u = old_u_u32 as usize;
        let bit = (old_bits[old_u >> 6] >> (old_u & 63)) & 1;
        out[new_u >> 6] |= bit << (new_u & 63);
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask;
    }
    out
}

pub fn permute_bits_new_to_old(
    new_bits: &[u64],
    new_to_old: &[u32],
    last_word_mask: u64,
) -> Vec<u64> {
    let n = new_to_old.len();
    let num_words = n.div_ceil(64);
    assert!(new_bits.len() >= num_words);
    let mut out = vec![0u64; num_words];
    for (new_u, &old_u_u32) in new_to_old.iter().enumerate() {
        let old_u = old_u_u32 as usize;
        let bit = (new_bits[new_u >> 6] >> (new_u & 63)) & 1;
        out[old_u >> 6] |= bit << (old_u & 63);
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask;
    }
    out
}

