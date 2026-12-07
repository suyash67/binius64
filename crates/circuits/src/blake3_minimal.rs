// Copyright 2026 The Binius Developers

//! A minimal BLAKE3 for Binius64: the compression function, two at a time.
//!
//! A Binius64 word is 64 bits and a BLAKE3 word is 32, so every wire here carries **two** BLAKE3
//! words, one per *lane*:
//!
//! ```text
//!     bits 32..64  lane 1
//!     bits  0..32  lane 0
//! ```
//!
//! BLAKE3's compression function is built from three operations, and each has a gate that acts on
//! the two lanes independently:
//!
//! | BLAKE3 operation    | Gate                                                    | Cost         |
//! |---------------------|---------------------------------------------------------|--------------|
//! | addition mod 2^32   | [`iadd_32`](binius_frontend::CircuitBuilder::iadd_32)   | 1 AND        |
//! | exclusive-or        | [`bxor`](binius_frontend::CircuitBuilder::bxor)         | linear, free |
//! | 32-bit right-rotate | [`rotr32`](binius_frontend::CircuitBuilder::rotr32)     | linear, free |
//!
//! So one pass over the gates of a single compression computes two of them, one in each lane,
//! and [`compress_2x`] is the whole of this module. It uses no hints and no chips.
//!
//! The lanes never interact: no carry crosses bit 32 and no rotation moves a bit between halves.
//! Lane 0 of the output is a function of lane 0 of the inputs alone, and likewise lane 1.

use std::array;

use binius_core::word::Word;
use binius_frontend::{CircuitBuilder, Wire};

/// BLAKE3 initialization vector, which is also the chaining value an unkeyed chunk starts from.
pub const IV: [u32; 8] = [
	0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Flag of the first block of a chunk.
pub const CHUNK_START: u32 = 1 << 0;
/// Flag of the last block of a chunk.
pub const CHUNK_END: u32 = 1 << 1;
/// Flag of the compression that produces the hash output.
pub const ROOT: u32 = 1 << 3;
/// Flag of every compression of a keyed hash.
pub const KEYED_HASH: u32 = 1 << 4;

/// The permutation BLAKE3 applies to the message words between rounds.
const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

/// Number of rounds in the compression function.
const ROUNDS: usize = 7;

/// The inputs of one compression that are fixed when the circuit is built.
///
/// These are constants rather than wires because they are determined by where a block sits in a
/// message of known length, never by the message itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompressParams {
	/// The 64-bit counter `t`: the chunk index for a block of a chunk.
	pub counter: u64,
	/// The number of message bytes in the block, `0..=64`.
	pub block_len: u32,
	/// The domain-separation flags, an OR of [`CHUNK_START`], [`CHUNK_END`], [`ROOT`], ….
	pub flags: u32,
}

/// Two BLAKE3 compressions, one in each 32-bit lane.
///
/// Lane `i` of the result is the BLAKE3 compression of lane `i` of `cv` and `block` under
/// `params[i]`, truncated to its first 8 output words — the new chaining value.
///
/// # Arguments
///
/// - `cv`: the 8-word input chaining value of each compression.
/// - `block`: the 16-word message block of each compression, each word little-endian.
/// - `params`: the counter, block length and flags of each compression.
///
/// # Lanes
///
/// Every bit of every input is read, so there is no "unused half" a caller may leave dirty: a
/// caller with a single compression to run still chooses what lane 1 computes, and ignores it.
///
/// # Cost
///
/// 336 AND constraints for the pair: 7 rounds of 8 `G` functions of 6 additions each.
pub fn compress_2x(
	builder: &CircuitBuilder,
	cv: [Wire; 8],
	block: [Wire; 16],
	params: [CompressParams; 2],
) -> [Wire; 8] {
	// A constant holding `lanes[0]` in lane 0 and `lanes[1]` in lane 1.
	let constant = |lanes: [u32; 2]| {
		builder.add_constant(Word(u64::from(lanes[0]) | u64::from(lanes[1]) << 32))
	};

	// The 16-word state: the chaining value, four IV words, then the counter, length and flags.
	let mut v: [Wire; 16] = array::from_fn(|i| match i {
		0..8 => cv[i],
		8..12 => constant([IV[i - 8]; 2]),
		12 => constant(params.map(|p| p.counter as u32)),
		13 => constant(params.map(|p| (p.counter >> 32) as u32)),
		14 => constant(params.map(|p| p.block_len)),
		_ => constant(params.map(|p| p.flags)),
	});

	let mut m = block;
	for _ in 0..ROUNDS {
		round(builder, &mut v, &m);
		m = MSG_PERMUTATION.map(|i| m[i]);
	}

	// Feed-forward: the chaining value is the first half of the state folded onto the second.
	array::from_fn(|i| builder.bxor(v[i], v[i + 8]))
}

/// One round: `G` on the four columns of the 4x4 state, then on its four diagonals.
fn round(builder: &CircuitBuilder, v: &mut [Wire; 16], m: &[Wire; 16]) {
	for i in 0..4 {
		g(builder, v, [i, 4 + i, 8 + i, 12 + i], m[2 * i], m[2 * i + 1]);
	}
	for i in 0..4 {
		let diagonal = [i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4];
		g(builder, v, diagonal, m[8 + 2 * i], m[9 + 2 * i]);
	}
}

/// The `G` function: mixes two message words `x`, `y` into four state words.
fn g(builder: &CircuitBuilder, v: &mut [Wire; 16], [a, b, c, d]: [usize; 4], x: Wire, y: Wire) {
	v[a] = builder.iadd_32(builder.iadd_32(v[a], v[b]), x);
	v[d] = builder.rotr32(builder.bxor(v[d], v[a]), 16);
	v[c] = builder.iadd_32(v[c], v[d]);
	v[b] = builder.rotr32(builder.bxor(v[b], v[c]), 12);
	v[a] = builder.iadd_32(builder.iadd_32(v[a], v[b]), y);
	v[d] = builder.rotr32(builder.bxor(v[d], v[a]), 8);
	v[c] = builder.iadd_32(v[c], v[d]);
	v[b] = builder.rotr32(builder.bxor(v[b], v[c]), 7);
}

#[cfg(test)]
mod tests {
	use binius_frontend::{Circuit, CircuitStat};
	use rand::{Rng, SeedableRng, rngs::StdRng};

	use super::*;
	// An independent implementation, used only as a test oracle for arbitrary parameters.
	use crate::blake3::ref_compress;

	/// The inputs of one lane's compression.
	#[derive(Clone, Copy)]
	struct Lane {
		cv: [u32; 8],
		block: [u32; 16],
		params: CompressParams,
	}

	/// The words of two lanes, as the packed words a wire carries.
	fn pack<const N: usize>(lane_0: [u32; N], lane_1: [u32; N]) -> [Word; N] {
		array::from_fn(|i| Word(u64::from(lane_0[i]) | u64::from(lane_1[i]) << 32))
	}

	/// A message of at most one block, as its 16 little-endian words, zero-padded.
	fn block_words(bytes: &[u8]) -> [u32; 16] {
		assert!(bytes.len() <= 64);
		let mut padded = [0u8; 64];
		padded[..bytes.len()].copy_from_slice(bytes);
		array::from_fn(|i| u32::from_le_bytes(padded[4 * i..4 * i + 4].try_into().unwrap()))
	}

	/// The first 32 bytes of a hash, as 8 little-endian words.
	fn hash_words(hash: &blake3::Hash) -> [u32; 8] {
		array::from_fn(|i| {
			u32::from_le_bytes(hash.as_bytes()[4 * i..4 * i + 4].try_into().unwrap())
		})
	}

	fn message(len: usize, seed: u8) -> Vec<u8> {
		(0..len)
			.map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
			.collect()
	}

	/// A circuit holding one [`compress_2x`] over private inputs.
	struct Fixture {
		circuit: Circuit,
		cv: [Wire; 8],
		block: [Wire; 16],
		out: [Wire; 8],
	}

	impl Fixture {
		/// Builds the circuit.
		///
		/// - With `assert_against_public`, `out` is fresh public wires the output is asserted equal
		///   to, so a test supplies the claimed output.
		/// - Without, `out` is the output itself, made public so a test can read it back.
		fn new(params: [CompressParams; 2], assert_against_public: bool) -> Self {
			let builder = CircuitBuilder::new();
			let cv = array::from_fn(|_| builder.add_witness());
			let block = array::from_fn(|_| builder.add_witness());
			let computed = compress_2x(&builder, cv, block, params);
			let out = if assert_against_public {
				let expected: [Wire; 8] = array::from_fn(|_| builder.add_inout());
				builder.assert_eq_v("out", computed, expected);
				expected
			} else {
				for wire in computed {
					builder.mark_inout(wire);
				}
				computed
			};
			Self {
				circuit: builder.build(),
				cv,
				block,
				out,
			}
		}
	}

	/// Runs the two compressions in circuit and returns what each lane computed.
	fn run(lanes: [Lane; 2]) -> [[u32; 8]; 2] {
		let fixture = Fixture::new(lanes.map(|lane| lane.params), false);
		let mut w = fixture.circuit.new_witness_filler();
		for (wire, word) in fixture.cv.into_iter().zip(pack(lanes[0].cv, lanes[1].cv)) {
			w[wire] = word;
		}
		for (wire, word) in fixture
			.block
			.into_iter()
			.zip(pack(lanes[0].block, lanes[1].block))
		{
			w[wire] = word;
		}
		fixture.circuit.populate_wire_witness(&mut w).unwrap();
		let out = fixture.out.map(|wire| w[wire].as_u64());

		let cs = fixture.circuit.constraint_system();
		cs.validate().unwrap();
		cs.verify(&w.into_value_vec()).unwrap();

		[
			out.map(|word| word as u32),
			out.map(|word| (word >> 32) as u32),
		]
	}

	fn random_lane(rng: &mut StdRng) -> Lane {
		Lane {
			cv: array::from_fn(|_| rng.next_u32()),
			block: array::from_fn(|_| rng.next_u32()),
			params: CompressParams {
				counter: rng.next_u64(),
				block_len: rng.next_u32() % 65,
				flags: rng.next_u32(),
			},
		}
	}

	fn reference(lane: &Lane) -> [u32; 8] {
		ref_compress(
			&lane.cv,
			&lane.block,
			lane.params.counter,
			lane.params.block_len,
			lane.params.flags,
		)
	}

	/// Each lane is the compression of its own inputs, for arbitrary and unrelated inputs,
	/// including full 64-bit counters and parameters that differ between the lanes.
	#[test]
	fn each_lane_matches_the_reference_compression() {
		let mut rng = StdRng::seed_from_u64(0);
		for _ in 0..16 {
			let lanes = [random_lane(&mut rng), random_lane(&mut rng)];
			assert_eq!(run(lanes), [reference(&lanes[0]), reference(&lanes[1])]);
		}
	}

	/// Against the `blake3` crate: lane 0 hashes a one-block message, lane 1 runs the keyed hash
	/// of a different one, so the lanes differ in chaining value, block, length and flags.
	#[test]
	fn single_block_hashes_match_the_blake3_crate() {
		let key: [u8; 32] = array::from_fn(|i| 0xa0 ^ i as u8);
		let key_words: [u32; 8] =
			array::from_fn(|i| u32::from_le_bytes(key[4 * i..4 * i + 4].try_into().unwrap()));

		for (len_0, len_1) in [(0, 64), (1, 63), (31, 33), (64, 0), (55, 55)] {
			let (msg_0, msg_1) = (message(len_0, 7), message(len_1, 99));
			let single_block = CHUNK_START | CHUNK_END | ROOT;
			let lanes = [
				Lane {
					cv: IV,
					block: block_words(&msg_0),
					params: CompressParams {
						counter: 0,
						block_len: len_0 as u32,
						flags: single_block,
					},
				},
				Lane {
					cv: key_words,
					block: block_words(&msg_1),
					params: CompressParams {
						counter: 0,
						block_len: len_1 as u32,
						flags: single_block | KEYED_HASH,
					},
				},
			];
			let expected = [
				hash_words(&blake3::hash(&msg_0)),
				hash_words(&blake3::keyed_hash(&key, &msg_1)),
			];
			assert_eq!(run(lanes), expected, "lengths {len_0} and {len_1}");
		}
	}

	/// The output of one [`compress_2x`] feeds the next: two two-block messages, one per lane,
	/// hashed by two chained cores and checked against the `blake3` crate.
	#[test]
	fn chained_cores_hash_two_block_messages() {
		let (msg_0, msg_1) = (message(100, 3), message(128, 200));

		let builder = CircuitBuilder::new();
		let blocks: [[Wire; 16]; 2] = array::from_fn(|_| array::from_fn(|_| builder.add_witness()));
		let iv = IV.map(|word| builder.add_constant(Word(u64::from(word) | u64::from(word) << 32)));
		let first = CompressParams {
			counter: 0,
			block_len: 64,
			flags: CHUNK_START,
		};
		let last = |len: usize| CompressParams {
			counter: 0,
			block_len: (len - 64) as u32,
			flags: CHUNK_END | ROOT,
		};
		let cv = compress_2x(&builder, iv, blocks[0], [first; 2]);
		let digest = compress_2x(&builder, cv, blocks[1], [last(msg_0.len()), last(msg_1.len())]);
		let expected: [Wire; 8] = array::from_fn(|_| builder.add_inout());
		builder.assert_eq_v("digest", digest, expected);
		let circuit = builder.build();

		let mut w = circuit.new_witness_filler();
		for (j, wires) in blocks.into_iter().enumerate() {
			let lane_0 = block_words(&msg_0[64 * j..(64 * (j + 1)).min(msg_0.len())]);
			let lane_1 = block_words(&msg_1[64 * j..(64 * (j + 1)).min(msg_1.len())]);
			for (wire, word) in wires.into_iter().zip(pack(lane_0, lane_1)) {
				w[wire] = word;
			}
		}
		let digests = pack(hash_words(&blake3::hash(&msg_0)), hash_words(&blake3::hash(&msg_1)));
		for (wire, word) in expected.into_iter().zip(digests) {
			w[wire] = word;
		}
		circuit.populate_wire_witness(&mut w).unwrap();
		circuit
			.constraint_system()
			.verify(&w.into_value_vec())
			.unwrap();
	}

	/// A claimed output that is wrong in a single bit of either lane is rejected.
	#[test]
	fn a_wrong_output_is_rejected_in_either_lane() {
		let mut rng = StdRng::seed_from_u64(1);
		let lanes = [random_lane(&mut rng), random_lane(&mut rng)];
		let correct = pack(reference(&lanes[0]), reference(&lanes[1]));

		// `None` claims the correct output; `Some((word, bit))` flips one bit of it.
		let accepts = |flip: Option<(usize, u32)>| {
			let fixture = Fixture::new(lanes.map(|lane| lane.params), true);
			let mut w = fixture.circuit.new_witness_filler();
			for (wire, word) in fixture.cv.into_iter().zip(pack(lanes[0].cv, lanes[1].cv)) {
				w[wire] = word;
			}
			for (wire, word) in fixture
				.block
				.into_iter()
				.zip(pack(lanes[0].block, lanes[1].block))
			{
				w[wire] = word;
			}
			for (wire, word) in fixture.out.into_iter().zip(correct) {
				w[wire] = word;
			}
			if let Some((word, bit)) = flip {
				w[fixture.out[word]] = Word(correct[word].as_u64() ^ 1 << bit);
			}
			fixture.circuit.populate_wire_witness(&mut w).is_ok()
		};

		assert!(accepts(None));
		for word in 0..8 {
			for bit in [0, 31, 32, 63] {
				assert!(!accepts(Some((word, bit))), "word {word}, bit {bit}");
			}
		}
	}

	/// The pair costs 336 AND constraints and nothing else nonlinear.
	#[test]
	fn the_pair_costs_336_and_constraints() {
		let fixture = Fixture::new([CompressParams::default(); 2], true);
		let stat = CircuitStat::collect(&fixture.circuit);
		assert_eq!(stat.n_and_constraints, 7 * 8 * 6);
		assert_eq!(stat.n_imul_constraints, 0);
		assert_eq!(stat.n_bmul_constraints, 0);
	}
}
