//! numpy's `default_rng(seed)`: SeedSequence -> PCG64 (XSL-RR, 128-bit state) -> ziggurat normal.
//! Ported from numpy/random (bit_generator.pyx, pcg64.h/c, distributions.c); NumPy is BSD-3-Clause.

use crate::zig::{FI_DOUBLE, KI_DOUBLE, WI_DOUBLE};

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

#[allow(clippy::excessive_precision)]
const ZIGGURAT_NOR_R: f64 = 3.6541528853610087963519472518;
#[allow(clippy::excessive_precision)]
const ZIGGURAT_NOR_INV_R: f64 = 0.27366123732975827203338247596;

const PCG_DEFAULT_MULTIPLIER: u128 = ((2549297995355413924u128) << 64) + 4865540595714422341u128;

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^= value >> XSHIFT;
    value
}

fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// `SeedSequence(seed)` for a non-negative integer seed (no spawn key), pool of 4 words.
fn seed_sequence_pool(seed: u64) -> [u32; POOL_SIZE] {
    // _int_to_uint32_array: little-endian 32-bit words, [0] for zero
    let entropy: Vec<u32> = if seed == 0 {
        vec![0]
    } else if seed >> 32 == 0 {
        vec![seed as u32]
    } else {
        vec![seed as u32, (seed >> 32) as u32]
    };
    let mut mixer = [0u32; POOL_SIZE];
    let mut hash_const = INIT_A;
    for (i, m) in mixer.iter_mut().enumerate() {
        *m = if i < entropy.len() {
            hashmix(entropy[i], &mut hash_const)
        } else {
            hashmix(0, &mut hash_const)
        };
    }
    for i_src in 0..POOL_SIZE {
        for i_dst in 0..POOL_SIZE {
            if i_src != i_dst {
                let h = hashmix(mixer[i_src], &mut hash_const);
                mixer[i_dst] = mix(mixer[i_dst], h);
            }
        }
    }
    for e in entropy.iter().skip(POOL_SIZE) {
        for m in mixer.iter_mut() {
            let h = hashmix(*e, &mut hash_const);
            *m = mix(*m, h);
        }
    }
    mixer
}

/// `generate_state(4, np.uint64)`.
fn generate_state_u64x4(pool: &[u32; POOL_SIZE]) -> [u64; 4] {
    let mut hash_const = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut data_val = pool[i % POOL_SIZE];
        data_val ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data_val = data_val.wrapping_mul(hash_const);
        data_val ^= data_val >> XSHIFT;
        *w = data_val;
    }
    let mut out = [0u64; 4];
    for (k, o) in out.iter_mut().enumerate() {
        *o = words[2 * k] as u64 | ((words[2 * k + 1] as u64) << 32);
    }
    out
}

pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    /// `np.random.default_rng(seed)` bit generator.
    pub fn new(seed: u64) -> Pcg64 {
        let val = generate_state_u64x4(&seed_sequence_pool(seed));
        let initstate = ((val[0] as u128) << 64) | val[1] as u128;
        let initseq = ((val[2] as u128) << 64) | val[3] as u128;
        let mut r = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER)
            .wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `random_standard_normal` (ziggurat).
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 0x1;
            let rabs = (r >> 1) & 0x000fffffffffffff;
            let mut x = rabs as f64 * WI_DOUBLE[idx];
            if sign & 0x1 == 1 {
                x = -x;
            }
            if rabs < KI_DOUBLE[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * (-self.next_double()).ln_1p();
                    let yy = -(-self.next_double()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 0x1 == 1 {
                            -(ZIGGURAT_NOR_R + xx)
                        } else {
                            ZIGGURAT_NOR_R + xx
                        };
                    }
                }
            } else if (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * self.next_double() + FI_DOUBLE[idx]
                < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    /// `rng.normal(loc, scale)`: `loc + scale * standard_normal`.
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }
}

#[cfg(test)]
mod tests {
    use super::Pcg64;

    /// Known answers from numpy 2.x: `default_rng(seed)`: first raw uint64, the first
    /// `standard_normal()` after it, the 3,000th normal after that, and the XOR of 3,000 normals' bits.
    #[test]
    fn matches_numpy_default_rng() {
        let cases: [(u64, u64, u64, u64, u64); 4] = [
            (
                9_000_000,
                0x4b151a65808dab8,
                0xbff3fedc4d0d9647,
                0x3feefa231656e1d9,
                0x5d4b69b0237940,
            ),
            (
                9_002_319,
                0xb0927f64fb1fd90b,
                0xbfceb2d1bcea8c1d,
                0xbfe4fcd488e51862,
                0xff380ae00e4e63f1,
            ),
            (
                0,
                0xa30febcfd9c2825f,
                0xbfc0e8cfe9bd45cc,
                0xbfd19f9ec2c57eb5,
                0xff4d0c7a53d3d1bd,
            ),
            (
                5_000_000_000,
                0xbcea75959278df82,
                0x3fd45ec358e75f2d,
                0xbff5284ee7cee827,
                0x7f00ad8fe1945143,
            ),
        ];
        for (seed, raw, first, last, xor) in cases {
            let mut r = Pcg64::new(seed);
            assert_eq!(r.next_u64(), raw, "seed {seed}");
            assert_eq!(r.standard_normal().to_bits(), first, "seed {seed}");
            let mut x = 0u64;
            let mut l = 0u64;
            for _ in 0..3000 {
                l = r.standard_normal().to_bits();
                x ^= l;
            }
            assert_eq!(l, last, "seed {seed}");
            assert_eq!(x, xor, "seed {seed}");
        }
    }
}
