//! The error type every fallible entry point of the crate returns.

use thiserror::Error;

/// An error from decoding or encoding a SpeedHQ picture.
///
/// The variants are deliberately coarse: a caller normally needs to distinguish only
/// "these bytes are not a valid picture" from "this build does not decode that
/// container".
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The payload, the requested geometry or the picture is not valid for the format.
    ///
    /// The message names the rule that failed and the format section it comes from.
    #[error("invalid value: {0}")]
    Invalid(&'static str),

    /// The payload uses a container or variant this build does not decode.
    #[error("not supported: {0}")]
    Unsupported(&'static str),
}
