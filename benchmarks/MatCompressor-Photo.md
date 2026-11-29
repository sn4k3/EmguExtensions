# MatCompressor benchmark: 8-bit photo

Compares every compressor in `MatCompressor.AvailableCompressors` on a real photo, as single-channel grey and 3-channel BGR.

## Setup

| | |
|---|---|
| Date | 2026-11-29 |
| Library | EmguExtensions v0.4.2 (Release, `net11.0`), Emgu.CV 5.1.0.6721 (`runtime.mini.windows`) |
| Runtime | .NET SDK 11.0.100 |
| CPU | Intel Core i9-13900K, Windows 11 |
| Image | 2576×1932 JPEG photo (indoor scene), decoded with `Imread` |
| 8U Grey | `Bgr2Gray` of the decoded image: 4.75 MiB raw |
| 8U BGR | Decoded image: 14.24 MiB raw |

Method:

- Each compressor runs at `Fastest`, `Optimal` and `SmallestSize` (`None` only once).
- One warm-up run first. Its output is decompressed and compared with the source, and every result was byte-exact.
- Each time is the median of 3 to 11 runs: runs stop after 2 s once at least 3 are done.
- Decompression writes into a preallocated `Mat`.
- Sizes are in KiB; ratio = raw size / compressed size; times are in ms.
- `GZip` and `ZLib` gave the same sizes and times as `Deflate`, so the tables show them in one row.

## 8U Grey

| Compressor | Level | Size KiB | Ratio | Compress ms | Decompress ms |
|---|---|---:|---:|---:|---:|
| None | — | 4860 | 1.00× | 0.9 | 0.1 |
| PNG | Fastest | 2136 | 2.28× | 71.6 | 26.3 |
| PNG | Optimal | 2032 | 2.39× | 135.3 | 25.0 |
| PNG | SmallestSize | 1830 | 2.66× | 3016.4 | 24.9 |
| TIFF | Fastest | 2408 | 2.02× | 56.0 | 24.1 |
| TIFF | Optimal | 2325 | 2.09× | 85.7 | 23.3 |
| TIFF | SmallestSize | 2197 | 2.21× | 365.8 | 23.4 |
| Deflate / GZip / ZLib | Fastest | 3651 | 1.33× | 24.4 | 11.5 |
| Deflate / GZip / ZLib | Optimal | 2935 | 1.66× | 65.4 | 10.7 |
| Deflate / GZip / ZLib | SmallestSize | 2789 | 1.74× | 148.2 | 12.2 |
| Brotli | Fastest | 3325 | 1.46× | 18.2 | 15.3 |
| Brotli | Optimal | 2983 | 1.63× | 59.8 | 12.9 |
| Brotli | SmallestSize | 2184 | 2.22× | 6336.0 | 15.3 |
| Zstandard | Fastest | 3564 | 1.36× | 12.4 | 4.6 |
| Zstandard | Optimal | 3029 | 1.60× | 21.1 | 4.4 |
| Zstandard | SmallestSize | 2350 | 2.07× | 1559.8 | 5.9 |
| Deflate+Delta | Fastest | 3242 | 1.50× | 23.8 | 10.8 |
| Deflate+Delta | Optimal | 2081 | 2.34× | 105.5 | 9.5 |
| Deflate+Delta | SmallestSize | 2055 | 2.37× | 561.4 | 10.4 |
| Brotli+Delta | Fastest | 2186 | 2.22× | 19.8 | 16.1 |
| Brotli+Delta | Optimal | 1974 | 2.46× | 66.2 | 10.6 |
| Brotli+Delta | SmallestSize | **1729** | **2.81×** | 7681.1 | 18.8 |
| Zstandard+Delta | Fastest | 2047 | 2.37× | 14.1 | 4.3 |
| Zstandard+Delta | Optimal | 2092 | 2.32× | 23.1 | 4.8 |
| Zstandard+Delta | SmallestSize | 1872 | 2.60× | 1991.3 | 5.0 |

## 8U BGR

| Compressor | Level | Size KiB | Ratio | Compress ms | Decompress ms |
|---|---|---:|---:|---:|---:|
| None | — | 14581 | 1.00× | 1.5 | 0.9 |
| PNG | Fastest | 5345 | 2.73× | 185.4 | 58.7 |
| PNG | Optimal | 4988 | 2.92× | 323.2 | 57.0 |
| PNG | SmallestSize | 4366 | 3.34× | 6549.4 | 55.9 |
| TIFF | Fastest | 6294 | 2.32× | 145.2 | 55.4 |
| TIFF | Optimal | 5990 | 2.43× | 215.0 | 52.1 |
| TIFF | SmallestSize | 5577 | 2.61× | 1232.3 | 51.7 |
| Deflate / GZip / ZLib | Fastest | 10212 | 1.43× | 69.3 | 26.7 |
| Deflate / GZip / ZLib | Optimal | 8966 | 1.63× | 180.1 | 27.8 |
| Deflate / GZip / ZLib | SmallestSize | 8172 | 1.78× | 216.7 | 33.0 |
| Brotli | Fastest | 9233 | 1.58× | 45.1 | 38.8 |
| Brotli | Optimal | 8883 | 1.64× | 159.7 | 36.1 |
| Brotli | SmallestSize | 6186 | 2.36× | 30092.8 | 52.9 |
| Zstandard | Fastest | 9781 | 1.49× | 32.8 | 11.8 |
| Zstandard | Optimal | 8769 | 1.66× | 79.2 | 15.4 |
| Zstandard | SmallestSize | 6892 | 2.12× | 2810.6 | 20.1 |
| Deflate+Delta | Fastest | 7863 | 1.85× | 50.6 | 27.9 |
| Deflate+Delta | Optimal | 5047 | 2.89× | 232.1 | 22.8 |
| Deflate+Delta | SmallestSize | 4849 | 3.01× | 1116.5 | 23.5 |
| Brotli+Delta | Fastest | 5483 | 2.66× | 53.4 | 39.6 |
| Brotli+Delta | Optimal | 4941 | 2.95× | 213.9 | 26.9 |
| Brotli+Delta | SmallestSize | **3869** | **3.77×** | 21887.3 | 36.8 |
| Zstandard+Delta | Fastest | 5338 | 2.73× | 39.4 | 12.1 |
| Zstandard+Delta | Optimal | 5204 | 2.80× | 57.3 | 13.3 |
| Zstandard+Delta | SmallestSize | 4073 | 3.58× | 6771.6 | 14.3 |

## Findings

- **Best overall: `Zstandard+Delta` at `Fastest`.**
  - Grey: 2.37× at 14 ms to compress and 4 ms to decompress. BGR: 2.73× at 39 ms and 12 ms.
  - Its files are smaller than every TIFF result and than PNG at `Fastest` (and `Optimal` on grey).
  - Compared with PNG `Fastest`, it compresses about 5× faster and decompresses about 5× faster.
- **The delta filter matters most.** On their own, the stream compressors (Deflate, Brotli, Zstandard) reach only 1.3–1.8×. The same compressors with the delta filter reach 2.3–3.8×.
- **PNG beats TIFF on this photo**, producing files 10–20% smaller at every level. A likely reason is that PNG picks a prediction filter for each row, while TIFF applies a single horizontal predictor.
- **`Zstandard+Delta` `Optimal` is no better than `Fastest` on photos.** On grey it is even slightly larger (2092 vs 2047 KiB); on BGR it is 2.5% smaller but takes 45% longer to compress.
- **Smallest output: `Brotli+Delta` at `SmallestSize`.**
  - Grey: 2.81×. BGR: 3.77×.
  - The cost is a very slow compression: 7.7 s on grey and 22 s on BGR.
  - `Zstandard+Delta` `SmallestSize` gets within about 8% of that size, compresses 3–4× faster and decompresses about 3× faster.
- **Fastest decompression: Zstandard**, with or without delta: 4–6 ms on grey and 12–20 ms on BGR. PNG and TIFF take 23–26 ms and 52–59 ms.
