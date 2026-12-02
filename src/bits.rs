//! The LSB-first bit reader of `the SHQ format description` §3.8.
//!
//! Every bit field in this codec is packed **least-significant-bit first**: the first
//! bit transmitted is bit 0 of the first byte, then bit 1, and so on. A multi-bit
//! integer field is transmitted with its least significant bit first. A Huffman code
//! is transmitted in the order it is written in §5, so the leftmost character of a
//! code word is the first bit on the wire.
//!
//! A reader is bounded by the slice it was created from: reading past the end is an
//! error, while peeking past the end reads zeros. Both behaviours are required by
//! §3.8 and are exercised by the tests below.

use crate::Error;

/// The widest field [`BitReader::peek`] or [`BitReader::read`] will produce.
///
/// §5.2's DC tables are at most 10 bits and §5.4's AC table at most 16; the reference
/// decoder reads them through a 16-bit lookup window.
const MAX_FIELD_BITS: u32 = 16;

/// Reads bit fields packed least-significant-bit first (§3.8).
///
/// The reader borrows the row chunk or slice it decodes: it never reads outside that
/// slice. Reading past the end yields [`Error::Invalid`]; peeking past the end
/// yields zeros, as §3.8 requires.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    /// The bounded input. The reader never looks outside it.
    bytes: &'a [u8],
    /// Number of bits consumed so far.
    position: usize,
}

impl<'a> BitReader<'a> {
    /// Creates a reader positioned on the first bit of `bytes`.
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// The number of bits left before the end of the slice.
    pub fn remaining(&self) -> usize {
        self.bytes
            .len()
            .saturating_mul(8)
            .saturating_sub(self.position)
    }

    /// Returns the next `n` bits without consuming them.
    ///
    /// Bits past the end of the slice read as zero (§3.8). `n` is clamped to the
    /// 16-bit window the codec uses; every caller in this crate passes a constant of
    /// at most 16.
    pub fn peek(&self, n: u32) -> u32 {
        let n = n.min(MAX_FIELD_BITS);

        if n == 0 {
            return 0;
        }

        let first_byte = self.position / 8;
        let bit_offset = (self.position % 8) as u32;
        let mask = (1u32 << n) - 1;

        // A window of at most 16 bits starting at any bit offset spans at most three
        // bytes, so while eight bytes remain one load holds it whole. This is the path
        // every field of a block takes.
        if let Some(eight) = self.bytes.get(first_byte..first_byte + 8) {
            let mut word = [0u8; 8];

            word.copy_from_slice(eight);

            return ((u64::from_le_bytes(word) >> bit_offset) as u32) & mask;
        }

        // Near the end of the slice fewer than eight bytes remain, so the window is
        // assembled from the bytes that are there and reads zeros past the end (§3.8).
        let mut window = 0u64;

        for index in 0..3 {
            let byte = match self.bytes.get(first_byte + index) {
                Some(&byte) => byte,
                // Peeking past the end reads zeros (§3.8).
                None => 0,
            };

            window |= u64::from(byte) << (8 * index as u32);
        }

        ((window >> bit_offset) as u32) & mask
    }

    /// Consumes and returns the next `n` bits (§3.8).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when fewer than `n` bits remain, or when `n`
    /// is wider than the 16-bit window.
    pub fn read(&mut self, n: u32) -> Result<u32, Error> {
        self.check(n)?;

        let value = self.peek(n);
        self.position += n as usize;

        Ok(value)
    }

    /// Consumes `n` bits without returning them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when fewer than `n` bits remain, or when `n`
    /// is wider than the 16-bit window.
    pub fn consume(&mut self, n: u32) -> Result<(), Error> {
        self.check(n)?;
        self.position += n as usize;

        Ok(())
    }

    /// Reads and discards `n` bits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when fewer than `n` bits remain.
    #[cfg(test)]
    pub fn skip(&mut self, n: u32) -> Result<(), Error> {
        self.consume(n)
    }

    /// Validates a field width and the number of bits available.
    fn check(&self, n: u32) -> Result<(), Error> {
        if n > MAX_FIELD_BITS {
            return Err(Error::Invalid("bit field is wider than the 16-bit window"));
        }

        if n as usize > self.remaining() {
            return Err(Error::Invalid(
                "bit field crosses the end of its row chunk (§3.9)",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_fields_least_significant_bit_first() {
        // 0b0000_0101: bit 0 = 1, bit 1 = 0, bit 2 = 1, bits 3..7 = 0.
        let mut reader = BitReader::new(&[0b0000_0101]);

        assert_eq!(reader.read(3).expect("three bits"), 0b101);
        assert_eq!(reader.read(2).expect("two bits"), 0b00);
        assert_eq!(reader.remaining(), 3);
    }

    #[test]
    fn fields_may_cross_byte_boundaries() {
        // The two bytes are 0x34, 0x12; LSB-first that is the 16-bit value 0x1234.
        let mut reader = BitReader::new(&[0x34, 0x12]);

        assert_eq!(reader.peek(16), 0x1234);
        assert_eq!(reader.read(8).expect("low byte"), 0x34);
        assert_eq!(reader.read(8).expect("high byte"), 0x12);
        assert_eq!(reader.remaining(), 0);
    }

    #[test]
    fn peek_does_not_consume() {
        // 0xAC: bits 0..3 are 0, 0, 1, 1, i.e. the value 0b1100.
        let mut reader = BitReader::new(&[0b1010_1100]);

        assert_eq!(reader.peek(4), 0b1100);
        assert_eq!(reader.peek(4), 0b1100);
        assert_eq!(reader.read(4).expect("four bits"), 0b1100);
        assert_eq!(reader.peek(4), 0b1010);
    }

    #[test]
    fn peeking_past_the_end_reads_zeros() {
        // 0x0F is all ones in bits 0..3 and all zeros in bits 4..7.
        let reader = BitReader::new(&[0x0F]);

        assert_eq!(reader.peek(8), 0x0F);
        assert_eq!(reader.peek(16), 0x0F);

        let mut reader = BitReader::new(&[0xFF]);

        assert_eq!(reader.read(8).expect("one byte"), 0xFF);
        assert_eq!(reader.remaining(), 0);
        assert_eq!(reader.peek(1), 0);
        assert_eq!(reader.peek(16), 0);

        assert_eq!(BitReader::new(&[]).peek(16), 0);
    }

    #[test]
    fn reading_past_the_end_is_an_error() {
        let mut reader = BitReader::new(&[0x00]);

        assert!(reader.read(9).is_err());
        assert!(reader.consume(9).is_err());
        assert!(reader.skip(9).is_err());

        assert_eq!(reader.read(8).expect("the whole byte"), 0);
        assert!(reader.read(1).is_err());
        assert!(reader.consume(1).is_err());
    }

    #[test]
    fn zero_width_reads_are_no_ops() {
        let mut reader = BitReader::new(&[]);

        assert_eq!(reader.read(0).expect("no bits"), 0);
        assert_eq!(reader.remaining(), 0);
    }

    #[test]
    fn consume_and_skip_advance_the_same_way() {
        let data = [0b1010_0101];
        let mut consumed = BitReader::new(&data);
        let mut skipped = BitReader::new(&data);

        consumed.consume(3).expect("consume");
        skipped.skip(3).expect("skip");

        assert_eq!(consumed.peek(8), skipped.peek(8));
        assert_eq!(consumed.remaining(), skipped.remaining());
    }

    #[test]
    fn fields_wider_than_the_window_are_rejected() {
        let mut reader = BitReader::new(&[0xFF; 4]);

        assert!(reader.read(17).is_err());
        assert!(reader.consume(17).is_err());
    }
}
