//! Decodes a payload this crate encoded and compares the result with the source pixels.
//!
//! This test uses only the public API: the same RGBA frame goes through
//! [`picture_from_rgba`], [`encode`] and [`decode`], and the decoded planes are
//! compared with the planes the encoder was handed. It is the crate's own round trip,
//! not a compatibility check against another implementation.

use shq::{Field, Layout, Picture, Plane, decode, encode, picture_from_rgba};

/// The picture the test encodes: the geometry the bench also uses.
const WIDTH: u32 = 96;

/// The picture's height.
const HEIGHT: u32 = 48;

/// A deterministic RGBA frame: a two-axis gradient with grain in both chroma channels,
/// so the codec sees AC and the colour conversion sees non-neutral chroma.
fn gradient(width: u32, height: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    let mut noise = 0x2545_f491u32;

    for y in 0..height {
        for x in 0..width {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);

            let grain = (noise >> 27) as u8;

            rgba.push((x * 255 / width) as u8 ^ grain);
            rgba.push((y * 255 / height) as u8 ^ grain);
            rgba.push((x + y) as u8);
            rgba.push(0xFF);
        }
    }

    rgba
}

/// The peak signal-to-noise ratio of two planes over their visible area.
fn psnr(source: &Plane, decoded: &Plane) -> f64 {
    assert_eq!(
        (source.width, source.height),
        (decoded.width, decoded.height),
        "the planes must have the same visible geometry"
    );

    let mut squared_error = 0.0f64;
    let mut count = 0u64;

    for y in 0..source.height as usize {
        for x in 0..source.width as usize {
            let expected = i32::from(source.data[y * source.stride + x]);
            let actual = i32::from(decoded.data[y * decoded.stride + x]);
            let difference = expected - actual;

            squared_error += f64::from(difference * difference);
            count += 1;
        }
    }

    if squared_error == 0.0 {
        return f64::INFINITY;
    }

    10.0 * (255.0 * 255.0 * count as f64 / squared_error).log10()
}

/// The largest absolute sample difference between two planes over the visible area.
fn worst_error(source: &Plane, decoded: &Plane) -> u32 {
    let mut worst = 0u32;

    for y in 0..source.height as usize {
        for x in 0..source.width as usize {
            let expected = i32::from(source.data[y * source.stride + x]);
            let actual = i32::from(decoded.data[y * decoded.stride + x]);

            worst = worst.max(expected.abs_diff(actual));
        }
    }

    worst
}

/// The planes the encoder was handed, for the three colour planes of a layout.
fn colour_planes(picture: &Picture) -> [&Plane; 3] {
    [&picture.planes[0], &picture.planes[1], &picture.planes[2]]
}

#[test]
fn decodes_a_payload_it_encodes() {
    let rgba = gradient(WIDTH, HEIGHT);
    let source = picture_from_rgba(WIDTH, HEIGHT, Layout::Shq2, &rgba).expect("source planes");

    // The two qualities of the encoder policy. The floors are one decibel below what
    // this deterministic gradient measures here (45.4, 45.8 and 45.5 dB at Q98; 31.4,
    // 32.4 and 32.0 dB at Q70) and the ceilings one sample above its worst errors
    // (6/4/5 and 20/17/21).
    for (quality, psnr_floor, error_ceiling) in [(98u8, 44.0, 8u32), (70, 30.0, 24)] {
        let payload = encode(&source, quality).expect("encode");
        let decoded =
            decode(&payload, Layout::Shq2, WIDTH, HEIGHT, Field::Progressive).expect("decode");

        assert_eq!(decoded.width, WIDTH);
        assert_eq!(decoded.height, HEIGHT);
        assert_eq!(decoded.layout, Layout::Shq2);
        assert_eq!(decoded.planes[3].width, 0, "SHQ2 carries no alpha plane");

        for (index, (source_plane, decoded_plane)) in colour_planes(&source)
            .iter()
            .zip(&decoded.planes)
            .enumerate()
        {
            let measured = psnr(source_plane, decoded_plane);

            assert!(
                measured >= psnr_floor,
                "plane {index} at Q{quality}: PSNR {measured:.2} dB is below {psnr_floor} dB"
            );
            assert!(
                worst_error(source_plane, decoded_plane) <= error_ceiling,
                "plane {index} at Q{quality}: a sample moved by more than {error_ceiling}"
            );
        }
    }
}
