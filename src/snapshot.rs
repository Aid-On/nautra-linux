use serde::de::{Error, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::fmt;

/// Read a JSON byte array with a limit enforced during deserialization.
pub(crate) struct SnapshotBytes<const LIMIT: usize>(pub Vec<u8>);

impl<'de, const LIMIT: usize> Deserialize<'de> for SnapshotBytes<LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor<const LIMIT: usize>;

        impl<'de, const LIMIT: usize> Visitor<'de> for BytesVisitor<LIMIT> {
            type Value = SnapshotBytes<LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a byte array of at most {LIMIT} bytes")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut bytes = Vec::new();
                while let Some(byte) = seq.next_element()? {
                    if bytes.len() == LIMIT {
                        return Err(A::Error::custom("snapshot byte array exceeds its limit"));
                    }
                    bytes.push(byte);
                }
                Ok(SnapshotBytes(bytes))
            }
        }

        deserializer.deserialize_seq(BytesVisitor::<LIMIT>)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_reader_enforces_byte_array_limit() -> serde_json::Result<()> {
        let SnapshotBytes(data) = serde_json::from_str::<SnapshotBytes<3>>("[11,22,33]")?;
        assert_eq!(data, [11, 22, 33]);
        assert!(serde_json::from_str::<SnapshotBytes<3>>("[11,22,33,44]").is_err());
        Ok(())
    }
}
