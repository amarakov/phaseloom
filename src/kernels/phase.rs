pub(crate) const U16_TURN: u32 = 65536;
pub const U16_HALF_TURN: u16 = 1u16 << 15;
pub(crate) const U16_QUARTER_TURN: u16 = 1u16 << 14;
pub(crate) const RAD_TO_U16: f64 = (U16_TURN as f64) / (2.0 * std::f64::consts::PI);

#[inline(always)]
pub fn rad_to_u16(rad: f64) -> u16 {
    (rad * RAD_TO_U16).round() as i64 as u16
}

#[inline(always)]
pub fn s1_pinned_bit_is_pos(phase: u16) -> bool {
    phase.wrapping_add(U16_QUARTER_TURN) < U16_HALF_TURN
}

