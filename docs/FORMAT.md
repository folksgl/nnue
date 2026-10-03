# Net file format 1 (arch 1)

All integers are little-endian. The total size is 803,896 bytes.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | magic `VYNN` |
| 4 | 4 | `format_version` u32 = 1 |
| 8 | 4 | `arch_id` u32 = 1 (768hm → 512 SCReLU → 8 buckets, QA 255, QB 64, SCALE 280) |
| 12 | 4 | payload length u32 = 803,872 |
| 16 | 786,432 | feature-transformer weights, i16 `[768][512]`, feature-major |
| 786,448 | 1,024 | feature-transformer biases, i16 `[512]` |
| 787,472 | 16,384 | output weights, i16 `[8][2][512]`: per bucket, side to move then other side |
| 803,856 | 32 | output biases, i32 `[8]` |
| 803,888 | 8 | FNV-1a 64 checksum of bytes 0..803,888 |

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

Older crates then reject the new files instead of misreading them.
