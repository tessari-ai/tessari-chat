//! Pickle opcode constants, supported opcode table and bounded byte cursor.

use crate::error::{Error, Result};

use super::types::PICKLE_MAX_STRING_BYTES;
use crate::weights::common::weights_err;

pub const PROTO: u8 = 0x80;
pub const STOP: u8 = 0x2E;
pub const MARK: u8 = 0x28;
pub const POP: u8 = 0x30;
pub const POP_MARK: u8 = 0x31;
pub const DUP: u8 = 0x32;
pub const NONE: u8 = 0x4E;
pub const NEWTRUE: u8 = 0x88;
pub const NEWFALSE: u8 = 0x89;
pub const INT: u8 = 0x49;
pub const BININT: u8 = 0x4A;
pub const BININT1: u8 = 0x4B;
pub const BININT2: u8 = 0x4D;
pub const LONG1: u8 = 0x8A;
pub const LONG4: u8 = 0x8B;
pub const BINFLOAT: u8 = 0x47;
pub const BINUNICODE: u8 = 0x58;
pub const SHORT_BINUNICODE: u8 = 0x8C;
pub const BINUNICODE8: u8 = 0x8D;
pub const BINBYTES: u8 = 0x42;
pub const SHORT_BINBYTES: u8 = 0x43;
pub const BINBYTES8: u8 = 0x8E;
pub const BINPUT: u8 = 0x71;
pub const LONG_BINPUT: u8 = 0x72;
pub const BINGET: u8 = 0x68;
pub const LONG_BINGET: u8 = 0x6A;
pub const MEMOIZE: u8 = 0x94;
pub const GLOBAL: u8 = 0x63;
pub const STACK_GLOBAL: u8 = 0x93;
pub const BINPERSID: u8 = 0x51;
pub const REDUCE: u8 = 0x52;
pub const NEWOBJ: u8 = 0x81;
pub const BUILD: u8 = 0x62;
pub const EMPTY_TUPLE: u8 = 0x29;
pub const TUPLE: u8 = 0x74;
pub const TUPLE1: u8 = 0x85;
pub const TUPLE2: u8 = 0x86;
pub const TUPLE3: u8 = 0x87;
pub const EMPTY_LIST: u8 = 0x5D;
pub const LIST: u8 = 0x6C;
pub const APPEND: u8 = 0x61;
pub const APPENDS: u8 = 0x65;
pub const EMPTY_DICT: u8 = 0x7D;
pub const DICT: u8 = 0x64;
pub const SETITEM: u8 = 0x73;
pub const SETITEMS: u8 = 0x75;
pub const FRAME: u8 = 0x95;

pub const OPCODE_NAME_PAIRS: &[(u8, &str)] = &[
    (PROTO, "PROTO"),
    (STOP, "STOP"),
    (MARK, "MARK"),
    (POP, "POP"),
    (POP_MARK, "POP_MARK"),
    (DUP, "DUP"),
    (NONE, "NONE"),
    (NEWTRUE, "NEWTRUE"),
    (NEWFALSE, "NEWFALSE"),
    (INT, "INT"),
    (BININT, "BININT"),
    (BININT1, "BININT1"),
    (BININT2, "BININT2"),
    (LONG1, "LONG1"),
    (LONG4, "LONG4"),
    (BINFLOAT, "BINFLOAT"),
    (BINUNICODE, "BINUNICODE"),
    (SHORT_BINUNICODE, "SHORT_BINUNICODE"),
    (BINUNICODE8, "BINUNICODE8"),
    (BINBYTES, "BINBYTES"),
    (SHORT_BINBYTES, "SHORT_BINBYTES"),
    (BINBYTES8, "BINBYTES8"),
    (BINPUT, "BINPUT"),
    (LONG_BINPUT, "LONG_BINPUT"),
    (BINGET, "BINGET"),
    (LONG_BINGET, "LONG_BINGET"),
    (MEMOIZE, "MEMOIZE"),
    (GLOBAL, "GLOBAL"),
    (STACK_GLOBAL, "STACK_GLOBAL"),
    (BINPERSID, "BINPERSID"),
    (REDUCE, "REDUCE"),
    (NEWOBJ, "NEWOBJ"),
    (BUILD, "BUILD"),
    (EMPTY_TUPLE, "EMPTY_TUPLE"),
    (TUPLE, "TUPLE"),
    (TUPLE1, "TUPLE1"),
    (TUPLE2, "TUPLE2"),
    (TUPLE3, "TUPLE3"),
    (EMPTY_LIST, "EMPTY_LIST"),
    (LIST, "LIST"),
    (APPEND, "APPEND"),
    (APPENDS, "APPENDS"),
    (EMPTY_DICT, "EMPTY_DICT"),
    (DICT, "DICT"),
    (SETITEM, "SETITEM"),
    (SETITEMS, "SETITEMS"),
    (FRAME, "FRAME"),
];

/// Bounded byte slice cursor; every read length checked against remaining slice.
pub struct ByteCursor<'a> {
    data: &'a [u8],
    pub pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| weights_err("pickle unexpected EOF reading u8"))?;
        self.pos = self
            .pos
            .checked_add(1)
            .ok_or_else(|| weights_err("cursor overflow"))?;
        Ok(b)
    }

    pub fn read_slice(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(weights_err(format!(
                "pickle read of {n} bytes exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        let start = self.pos;
        self.pos = start
            .checked_add(n)
            .ok_or_else(|| weights_err("cursor advance overflow"))?;
        self.data
            .get(start..self.pos)
            .ok_or_else(|| weights_err("slice bounds invalid"))
    }

    pub fn read_string_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        if n > PICKLE_MAX_STRING_BYTES {
            return Err(weights_err(format!(
                "pickle bytes/string length {n} exceeds cap {PICKLE_MAX_STRING_BYTES}"
            )));
        }
        Ok(self.read_slice(n)?.to_vec())
    }

    pub fn read_line(&mut self) -> Result<&'a [u8]> {
        let tail = self
            .data
            .get(self.pos..)
            .ok_or_else(|| weights_err("cursor line out of bounds"))?;
        let rel_end = tail
            .iter()
            .position(|b| *b == b'\n')
            .ok_or_else(|| weights_err("unterminated newline string in pickle"))?;
        if rel_end > PICKLE_MAX_STRING_BYTES {
            return Err(weights_err("pickle newline string exceeds max length"));
        }
        let s = self.read_slice(rel_end)?;
        self.read_u8()?; // consume '\n'
        Ok(s)
    }

    pub fn read_u64_le(&mut self) -> Result<u64> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    pub fn read_f64_be(&mut self) -> Result<f64> {
        let s = self.read_slice(8)?;
        Ok(f64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    pub fn read_long_le_signed(&mut self, n: usize) -> Result<i64> {
        if n > 8 {
            return Err(weights_err(format!(
                "pickle LONG int of {n} bytes exceeds i64 width"
            )));
        }
        let s = self.read_slice(n)?;
        if s.is_empty() {
            return Ok(0);
        }
        let mut acc = 0u64;
        for b in s.iter().rev() {
            acc = (acc << 8) | u64::from(*b);
        }
        if s[s.len() - 1] & 0x80 != 0 && n < 8 {
            let bits = n
                .checked_mul(8)
                .ok_or_else(|| weights_err("shift overflow"))?;
            let mask: u64 = u64::MAX << bits;
            acc |= mask;
        }
        Ok(i64::from_ne_bytes(acc.to_ne_bytes()))
    }
}

pub(crate) fn unsupported_op(op_byte: u8, pos: usize) -> Error {
    Error::Unsupported {
        feature: format!("pickle opcode 0x{op_byte:02x} at byte offset {pos}"),
    }
}
