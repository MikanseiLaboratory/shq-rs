//! Picture layouts and field positions carried by the video extension header.
//!
//! The layout tag decides the sampling, whether an alpha plane is present and how
//! many blocks a macroblock holds. See the SHQ format description §2.2.

/// How chroma is subsampled relative to luma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sampling {
    /// 4:2:0: chroma is halved horizontally and vertically.
    Yuv420,
    /// 4:2:2: chroma is halved horizontally.
    Yuv422,
    /// 4:4:4: chroma has the same resolution as luma.
    Yuv444,
}

/// Where a picture sits in a frame's field structure (§2.1).
///
/// The codec decodes each field on its own: a field picture carries the field's own
/// height, and `First` and `Second` hold every second line of the frame, starting at
/// line 0 and line 1. Only [`Field::Unspecified`] changes what the decoder does, and
/// it does so by rejecting the payload: the format accepts that value in the header
/// but refuses it for a coded picture (§3.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    /// A whole progressive frame.
    Progressive,
    /// The even lines of a frame.
    First,
    /// The odd lines of a frame.
    Second,
    /// Accepted by the header but refused for a new-format payload.
    Unspecified,
}

/// The picture layouts this crate can name.
///
/// The first five are the intra codec's own layouts; the rest are carried by the
/// same container but are not decoded here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// 4:2:0, no alpha.
    Shq0,
    /// 4:2:2, no alpha.
    Shq2,
    /// 4:4:4, no alpha.
    Shq4,
    /// 4:2:2 with alpha.
    Shq7,
    /// 4:4:4 with alpha.
    Shq9,
    /// A compressed picture carried as access units.
    H264,
    /// A compressed picture carried as access units.
    Hevc,
    /// A compressed picture carried as access units.
    Av01,
    /// A payload of changed rectangles rather than a whole picture.
    Regions,
}

impl Layout {
    /// The four bytes carried in the extension header.
    pub const fn tag(self) -> [u8; 4] {
        match self {
            Self::Shq0 => *b"SHQ0",
            Self::Shq2 => *b"SHQ2",
            Self::Shq4 => *b"SHQ4",
            Self::Shq7 => *b"SHQ7",
            Self::Shq9 => *b"SHQ9",
            Self::H264 => *b"H264",
            Self::Hevc => *b"HEVC",
            Self::Av01 => *b"AV01",
            Self::Regions => *b"IDNR",
        }
    }

    /// Reads a tag.
    pub fn from_tag(tag: &[u8]) -> Option<Self> {
        match tag {
            b"SHQ0" => Some(Self::Shq0),
            b"SHQ2" => Some(Self::Shq2),
            b"SHQ4" => Some(Self::Shq4),
            b"SHQ7" => Some(Self::Shq7),
            b"SHQ9" => Some(Self::Shq9),
            b"H264" => Some(Self::H264),
            b"HEVC" => Some(Self::Hevc),
            b"AV01" => Some(Self::Av01),
            b"IDNR" => Some(Self::Regions),
            _ => None,
        }
    }

    /// Whether the payload is a picture this crate decodes.
    pub const fn is_decoded_picture(self) -> bool {
        matches!(
            self,
            Self::Shq0 | Self::Shq2 | Self::Shq4 | Self::Shq7 | Self::Shq9
        )
    }

    /// The sampling, for the layouts that have one.
    pub const fn sampling(self) -> Option<Sampling> {
        match self {
            Self::Shq0 => Some(Sampling::Yuv420),
            Self::Shq2 | Self::Shq7 => Some(Sampling::Yuv422),
            Self::Shq4 | Self::Shq9 => Some(Sampling::Yuv444),
            _ => None,
        }
    }

    /// Whether the picture carries an alpha plane.
    pub const fn has_alpha(self) -> bool {
        matches!(self, Self::Shq7 | Self::Shq9)
    }

    /// The chroma macroblock size, for the layouts that have one.
    pub const fn chroma_mb(self) -> Option<(u32, u32)> {
        match self {
            Self::Shq0 => Some((8, 8)),
            Self::Shq2 | Self::Shq7 => Some((8, 16)),
            Self::Shq4 | Self::Shq9 => Some((16, 16)),
            _ => None,
        }
    }

    /// How many coded blocks one macroblock holds, alpha included.
    pub const fn blocks_per_macroblock(self) -> Option<u32> {
        match self {
            Self::Shq0 => Some(6),
            Self::Shq2 => Some(8),
            Self::Shq4 => Some(12),
            Self::Shq7 => Some(12),
            Self::Shq9 => Some(16),
            _ => None,
        }
    }

    /// The size of each plane for a picture of `width` × `height`.
    ///
    /// The order is luma, blue-difference chroma, red-difference chroma, and then
    /// alpha when the layout carries one.
    pub fn plane_dims(self, width: u32, height: u32) -> Option<[(u32, u32); 4]> {
        let sampling = self.sampling()?;

        let chroma_w = match sampling {
            Sampling::Yuv444 => width,
            Sampling::Yuv422 | Sampling::Yuv420 => width.div_ceil(2),
        };
        let chroma_h = match sampling {
            Sampling::Yuv420 => height.div_ceil(2),
            Sampling::Yuv422 | Sampling::Yuv444 => height,
        };

        let luma = (width, height);
        let chroma = (chroma_w, chroma_h);
        let alpha = if self.has_alpha() {
            (width, height)
        } else {
            (0, 0)
        };

        Some([luma, chroma, chroma, alpha])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_round_trip() {
        for layout in [
            Layout::Shq0,
            Layout::Shq2,
            Layout::Shq4,
            Layout::Shq7,
            Layout::Shq9,
            Layout::H264,
            Layout::Hevc,
            Layout::Av01,
            Layout::Regions,
        ] {
            assert_eq!(Layout::from_tag(&layout.tag()), Some(layout));
        }
    }

    #[test]
    fn sampling_matches_the_documented_table() {
        assert_eq!(Layout::Shq0.sampling(), Some(Sampling::Yuv420));
        assert_eq!(Layout::Shq2.sampling(), Some(Sampling::Yuv422));
        assert_eq!(Layout::Shq7.sampling(), Some(Sampling::Yuv422));
        assert_eq!(Layout::Shq4.sampling(), Some(Sampling::Yuv444));
        assert_eq!(Layout::Shq9.sampling(), Some(Sampling::Yuv444));
        assert_eq!(Layout::H264.sampling(), None);
    }

    #[test]
    fn alpha_only_on_the_keyed_layouts() {
        assert!(!Layout::Shq2.has_alpha());
        assert!(Layout::Shq7.has_alpha());
        assert!(Layout::Shq9.has_alpha());
        assert!(!Layout::H264.has_alpha());
    }

    #[test]
    fn block_counts_match_the_documented_table() {
        assert_eq!(Layout::Shq0.blocks_per_macroblock(), Some(6));
        assert_eq!(Layout::Shq2.blocks_per_macroblock(), Some(8));
        assert_eq!(Layout::Shq4.blocks_per_macroblock(), Some(12));
        assert_eq!(Layout::Shq7.blocks_per_macroblock(), Some(12));
        assert_eq!(Layout::Shq9.blocks_per_macroblock(), Some(16));
    }

    #[test]
    fn plane_sizes_follow_the_sampling() {
        let dims = Layout::Shq2.plane_dims(1920, 1080).expect("4:2:2");

        assert_eq!(dims[0], (1920, 1080));
        assert_eq!(dims[1], (960, 1080));
        assert_eq!(dims[3], (0, 0));

        let dims = Layout::Shq0.plane_dims(1920, 1080).expect("4:2:0");

        assert_eq!(dims[1], (960, 540));

        let dims = Layout::Shq7.plane_dims(1280, 720).expect("keyed");

        assert_eq!(dims[2], (640, 720));
        assert_eq!(dims[3], (1280, 720));
    }

    #[test]
    fn unknown_tags_are_rejected() {
        assert_eq!(Layout::from_tag(b"XXXX"), None);
    }
}
