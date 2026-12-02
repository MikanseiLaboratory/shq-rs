# Test fixtures

`flat-colour.shq` and `flat-colour.rgba` are the payload and the RGBA reference of the
`flat-colour` capture fixture in `avconduit`'s `fixtures/captures/` directory, copied
here so this crate's fixture test needs no other checkout.

The container the source fixture ships is 228 bytes: a 12-byte container header, a
57-byte picture extension header and a 159-byte SHQ payload. `flat-colour.shq` holds
that payload verbatim, starting at byte 69 of the container (first byte `0xC6`, quality
98); byte-exact splitting is described in `avconduit`'s `crates/avconduit-relay/src/container.rs`.
`flat-colour.rgba` holds the 96 × 48 RGBA picture the fixture was generated from.

The fixture is synthetic: `avconduit`'s `xtask` renders a deterministic flat-colour
picture, encodes it and writes the source picture as the reference. It therefore proves
that this decoder reads a stream produced outside this crate, and it is not evidence of
compatibility with an independent peer implementation.

The source fixture's `expected.txt` records `layout=SHQ2`, `width=96`, `height=48` and
`min_psnr=45.2`. The PSNR floor is that file's value; the container-level measurement is
over RGBA, while `tests/captured_fixture.rs` measures the three colour planes, so the
two numbers are not directly comparable.
