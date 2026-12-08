# Net file format 1 (arch 2 and arch 1)

All integers are little-endian. An arch-2 file (8 king buckets, crate 0.2.0) is 6,308,920 bytes.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | magic `VYNN` |
| 4 | 4 | `format_version` u32 = 1 |
| 8 | 4 | `arch_id` u32 = 2 (768hm × 8 king buckets → 512 SCReLU → 8 buckets, QA 255, QB 64, SCALE 280) |
| 12 | 4 | payload length u32 = 6,308,896 |
| 16 | 6,291,456 | feature-transformer weights, i16 `[6144][512]`, feature-major (bucket 0's 768 rows first) |
| 6,291,472 | 1,024 | feature-transformer biases, i16 `[512]` |
| 6,292,496 | 16,384 | output weights, i16 `[8][2][512]`: per bucket, side to move then other side |
| 6,308,880 | 32 | output biases, i32 `[8]` |
| 6,308,912 | 8 | FNV-1a 64 checksum of bytes 0..6,308,912 |

## Arch 1

An arch-1 file (no king buckets, crate 0.1.0) has the same layout with 768 rows of
feature-transformer weights instead of 6,144. Crate 0.2.0 reads both and copies an arch-1 feature
transformer into every bucket.

| Offset | Bytes | Field |
|---|---|---|
| 8 | 4 | `arch_id` u32 = 1 |
| 12 | 4 | payload length u32 = 803,872 |
| 16 | 786,432 | feature-transformer weights, i16 `[768][512]` |
| 786,448 | 1,024 | feature-transformer biases |
| 787,472 | 16,384 | output weights |
| 803,856 | 32 | output biases |
| 803,888 | 8 | checksum of bytes 0..803,888 |

The total is 803,896 bytes.

## Loader errors

`Network::from_bytes` returns `Err` for each of the following; it never panics:

| Condition | Error |
|---|---|
| Input shorter than the header | `Truncated` |
| Wrong magic | `BadMagic` |
| Unknown format version | `UnsupportedFormat` |
| Unknown architecture | `UnsupportedArch` |
| Wrong payload length or total length | `WrongLength` |
| Checksum mismatch | `ChecksumMismatch` |
| Out-of-range parameters | `AccumulatorOverflow`, `OutputWeightRange` |

## Changing the format

A change to the layout or the arithmetic needs both:
- a new `format_version` or `arch_id`;
- a new crate version.

Older crates then reject the new files instead of misreading them. Crate 0.1.0, for example,
rejects arch-2 files with `UnsupportedArch`.
